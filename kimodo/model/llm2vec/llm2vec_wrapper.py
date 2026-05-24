# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LLM2Vec encoder wrapper for Kimodo text conditioning."""

import logging
import os
import time

import numpy as np
import torch

_log = logging.getLogger("kimodo.llm2vec")


# transformers 5.x bug: `caching_allocator_warmup` walks the expanded
# device_map and calls get_parameter_or_buffer() on every key. For
# bnb-quantized models (Linear8bitLt.SCB, Linear4bit's nested .weight),
# some entries fail the lookup and raise AttributeError. The function is
# purely a perf optimization (pre-warms the GPU caching allocator) so a
# no-op for the bnb path is correctness-safe. We install the shim at
# import time so any process loading this wrapper gets it.
def _install_caching_allocator_shim() -> None:
    try:
        import transformers.modeling_utils as _hf_mu
    except ImportError:
        return
    if not hasattr(_hf_mu, "caching_allocator_warmup"):
        return
    if getattr(_hf_mu.caching_allocator_warmup, "_kimodo_shimmed", False):
        return
    _orig = _hf_mu.caching_allocator_warmup

    def _safe(model, expanded_device_map, hf_quantizer):
        if hf_quantizer is not None:
            return
        try:
            return _orig(model, expanded_device_map, hf_quantizer)
        except AttributeError:
            return

    _safe._kimodo_shimmed = True  # type: ignore[attr-defined]
    _hf_mu.caching_allocator_warmup = _safe


_install_caching_allocator_shim()

from .llm2vec import LLM2Vec


class LLM2VecEncoder:
    """LLM2Vec text embeddings."""

    def __init__(
        self,
        base_model_name_or_path: str,
        peft_model_name_or_path: str,
        dtype: str,
        llm_dim: int,
        device: str = "auto",
        quantize: str | None = None,
    ) -> None:
        torch_dtype = getattr(torch, dtype)
        self.llm_dim = llm_dim

        cache_dir = os.environ.get("HUGGINGFACE_CACHE_DIR")

        if "TEXT_ENCODERS_DIR" in os.environ:
            base_model_name_or_path = os.path.join(os.environ["TEXT_ENCODERS_DIR"], base_model_name_or_path)
            peft_model_name_or_path = os.path.join(os.environ["TEXT_ENCODERS_DIR"], peft_model_name_or_path)

        # Pre-quantized export shortcut. If LLM2VEC_LOCAL_BASE points at the
        # `base/` dir produced by qbench_export.py, load from it: bnb-quant
        # weights are already on disk so transformers skips the bf16->4-bit
        # conversion (peak VRAM ~5GB instead of ~15GB; disk ~4.5GB instead
        # of ~16GB). The supervised adapter is saved separately under
        # `supervised_adapter/`; LLM2VEC_LOCAL_PEFT points at it so the
        # bundled LLM2Vec.from_pretrained still applies it on top.
        # Quantization mode is encoded in base/config.json's
        # quantization_config so the loader re-applies bnb automatically.
        local_base = os.environ.get("LLM2VEC_LOCAL_BASE")
        local_peft = os.environ.get("LLM2VEC_LOCAL_PEFT")
        # Validate via `config.json`, NOT just `os.path.isdir`. An empty
        # directory passes `isdir` and silently routes us to the
        # hub-bf16-then-on-the-fly-4bit path (~16 GB peak RSS, ~24 s
        # cold-convert) — which has OOM-killed neighboring processes
        # in production. Treat empty/incomplete export dirs as missing
        # and fall back to the hub `base_model_name_or_path` argument
        # the caller passed in.
        if local_base and os.path.isfile(os.path.join(local_base, "config.json")):
            base_model_name_or_path = local_base
            if local_peft and os.path.isfile(
                os.path.join(local_peft, "adapter_config.json")
            ):
                peft_model_name_or_path = local_peft
        elif local_base:
            import warnings as _warn
            _warn.warn(
                f"LLM2VEC_LOCAL_BASE={local_base!r} has no config.json — "
                "ignoring and loading from the hub. Run "
                "`hf download matbee/kimodo-llm2vec-nf4 --local-dir "
                f"{os.path.dirname(local_base) or local_base}` to populate it.",
                RuntimeWarning,
                stacklevel=2,
            )

        # bitsandbytes quantization. LLM2Vec.from_pretrained forwards **kwargs
        # to AutoModel.from_pretrained, so a `quantization_config` reaches HF
        # cleanly. Modes:
        #   none / unset   -> bf16 (current behavior, ~16GB VRAM for Llama-3-8B)
        #   nf4            -> 4-bit NormalFloat4   (~5GB VRAM, recommended)
        #   fp4            -> 4-bit FP4
        #   int8           -> 8-bit                (~9GB VRAM, lossless-ish)
        # Override at the call site or via env: LLM2VEC_QUANTIZE=nf4
        quantize = (quantize or os.environ.get("LLM2VEC_QUANTIZE", "")).lower() or None

        env_device = os.environ.get("TEXT_ENCODER_DEVICE")
        if env_device:
            device = env_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device
        self._quantized = quantize is not None

        # low_cpu_mem_usage=True streams weight shards meta->GPU instead of
        # materializing a full ~16GB CPU copy of the Llama-3-8B base. Cuts
        # peak host RSS from ~16GB to ~2GB (largest single shard).
        model_kwargs: dict = {
            "torch_dtype": torch_dtype,
            "cache_dir": cache_dir,
            "low_cpu_mem_usage": True,
        }
        if self._quantized:
            if not device.startswith("cuda"):
                raise RuntimeError(
                    f"LLM2VEC_QUANTIZE={quantize!r} requires a CUDA device; got "
                    f"{device!r}. Unset LLM2VEC_QUANTIZE or set TEXT_ENCODER_DEVICE=cuda:0."
                )
            try:
                from transformers import BitsAndBytesConfig  # noqa: WPS433
            except ImportError as exc:
                raise RuntimeError(
                    "LLM2VEC_QUANTIZE set but bitsandbytes is not installed in this venv. "
                    "Install with: <kimodo .venv>/bin/pip install 'bitsandbytes>=0.43'"
                ) from exc

            if quantize in ("nf4", "fp4"):
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type=quantize,
                    bnb_4bit_compute_dtype=torch_dtype,
                    bnb_4bit_use_double_quant=True,
                )
            elif quantize == "int8":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            else:
                raise ValueError(
                    f"LLM2VEC_QUANTIZE must be one of nf4|fp4|int8, got {quantize!r}"
                )
            # bitsandbytes places weights on GPU at load time via device_map.
            # transformers >=5 trips on the explicit {"": device} shape during
            # `caching_allocator_warmup` for bnb-quantized models. Use "auto"
            # instead — pin to a single GPU upstream by setting
            # CUDA_VISIBLE_DEVICES so "auto" can't stripe across cards.
            model_kwargs["device_map"] = "auto"

        # Loud, single-line summary of the quantization mode + source so the
        # operator can tell at a glance whether the daemon picked NF4 (the
        # ~5 GB VRAM target) or fell through to BF16 (the ~16 GB OOM-bait
        # path). Emitted just BEFORE `from_pretrained` so progress bars from
        # transformers' weight loader appear directly under it. Goes to
        # both `print` (for stdout consumers like kimodo_daemon) and the
        # standard logger (for everyone else).
        _is_local_base = os.path.isfile(
            os.path.join(base_model_name_or_path, "config.json")
        ) if isinstance(base_model_name_or_path, str) else False
        _mode_tag = (
            f"4-bit/{quantize}"
            if quantize in ("nf4", "fp4")
            else "8-bit"
            if quantize == "int8"
            else f"{dtype}"
        )
        _source_tag = "local-prequantized" if _is_local_base else "hub"
        _summary = (
            f"LLM2VecEncoder.from_pretrained: mode={_mode_tag.upper()} "
            f"device={device} dtype={dtype} compute_dtype={torch_dtype} "
            f"source={_source_tag} base={base_model_name_or_path!r} "
            f"peft={peft_model_name_or_path!r}"
        )
        _log.info(_summary)
        # Also emit on stderr so callers without configured logging
        # (kimodo_daemon, run_text_encoder_server) still see it.
        print(f"[LLM2Vec] {_summary}", flush=True)

        _t0 = time.time()
        self.model = LLM2Vec.from_pretrained(
            base_model_name_or_path=base_model_name_or_path,
            peft_model_name_or_path=peft_model_name_or_path,
            **model_kwargs,
        )

        # Post-load summary: confirm what landed on GPU + how long it took
        # + peak VRAM. With NF4 we expect ~5 GB; BF16 is ~16 GB. If the
        # number drifts you know the load path silently regressed.
        _load_secs = time.time() - _t0
        _peak_vram_gb = None
        if torch.cuda.is_available() and device.startswith("cuda"):
            try:
                _peak_vram_gb = (
                    torch.cuda.max_memory_allocated()
                    / (1024 ** 3)
                )
            except Exception:
                _peak_vram_gb = None
        _peak_str = (
            f"peak_vram_gb={_peak_vram_gb:.2f}" if _peak_vram_gb is not None else "peak_vram_gb=n/a"
        )
        _post = (
            f"LLM2VecEncoder loaded: mode={_mode_tag.upper()} "
            f"load_secs={_load_secs:.1f} {_peak_str}"
        )
        _log.info(_post)
        print(f"[LLM2Vec] {_post}", flush=True)

        # Quantized models are already placed by `device_map`; calling .to() on
        # them raises in transformers/bitsandbytes. Skip when quantized.
        if not self._quantized and device is not None:
            self.model = self.model.to(device)

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        # LLM2Vec.encode (single-GPU branch) calls `self.to(device)`
        # on the LLM2Vec instance. For bnb 4-bit/8-bit weights,
        # transformers raises ValueError on .to(): the weights are
        # already pinned by `device_map`. Patch the bound `.to` to a
        # no-op when quantized so the encode path doesn't crash.
        if self._quantized:
            self.model.to = lambda *a, **kw: self.model  # type: ignore[assignment]

    def to(self, device: torch.device):
        if self._quantized:
            # bnb-quantized weights are pinned to their original GPU; ignore.
            return self
        self.model = self.model.to(device)
        self._device = str(device) if not isinstance(device, str) else device
        return self

    def eval(self):
        self.model.eval()
        return self

    def get_device(self):
        return self.model.model.device

    def __call__(self, text: list[str] | str):
        is_string = False
        if isinstance(text, str):
            text = [text]
            is_string = True

        # LLM2Vec.encode auto-shards across GPUs when
        # torch.cuda.device_count() > 1: it spawns a multiprocessing.Pool
        # and `apply_async`s self._encode, which pickles the model. With
        # bnb-quantized weights + accelerate's device_map="auto", every
        # submodule has an `add_hook_to_module.<locals>.new_forward`
        # closure attached — closures over locals are not picklable, so
        # the encode crashes immediately. We always pass batch_size=1
        # and one prompt at a time, so multi-GPU sharding is useless
        # anyway. Force the in-process branch by temporarily overriding
        # torch.cuda.device_count for the duration of the encode call.
        # Done here (not via CUDA_VISIBLE_DEVICES) so the rest of the
        # process — kimodo's diffusion model on cuda:0, anything else
        # using cuda:1 — keeps full visibility.
        _orig_device_count = torch.cuda.device_count
        torch.cuda.device_count = lambda: 1
        try:
            with torch.no_grad():
                encoded_text = self.model.encode(
                    text,
                    # IMPORTANT: different batch sizes unexpectedly change the output embeddings, so we always set it to 1
                    #            here for repeatability no matter how many texts are being encoded. This
                    #            is a fundamental issue with transformers, and is especially bad at lower
                    #            precisions (https://github.com/huggingface/transformers/issues/25420#issuecomment-1775317535)
                    #            note: this is an internal batch size used by llm2vec - the text list can still be of arbitrary length.
                    batch_size=1,
                    show_progress_bar=False,
                    device=self._device,
                )
        finally:
            torch.cuda.device_count = _orig_device_count

        assert len(encoded_text.shape)
        assert self.llm_dim == encoded_text.shape[-1]

        encoded_text = encoded_text[:, None]
        lengths = np.ones(len(encoded_text), dtype=int).tolist()

        if is_string:
            encoded_text = encoded_text[0]
            lengths = lengths[0]

        encoded_text = torch.tensor(encoded_text).to(self._device)
        return encoded_text, lengths
