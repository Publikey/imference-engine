"""The MOSS-Image classes the engine instantiates: the vendored model and
pipeline (``pipeline.py``, kept as close to upstream as possible) plus what
upstream does not ship — LoRA loading.

- ``MossImageTransformer`` adds peft adapter support to the vendored
  transformer (``PeftAdapterMixin``): same weights, same config, same forward.
- ``MossImageEnginePipeline`` adds the pipeline-level LoRA API the engine's
  ``LoRAManager`` drives (``load_lora_weights`` / ``set_adapters`` /
  ``enable_lora`` / ``disable_lora`` / ``delete_adapters``). Files are
  normalized by ``lora_convert.to_peft_state_dict`` — three key layouts are in
  circulation, one of them with fused q/k/v projections.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

from diffusers.loaders.lora_base import LoraBaseMixin
from diffusers.loaders.peft import PeftAdapterMixin

from imference_engine.mossimage.pipeline import MOSSImagePipeline, MOSSImageTransformer

logger = logging.getLogger(__name__)


class MossImageTransformer(MOSSImageTransformer, PeftAdapterMixin):
    """The vendored MOSS-Image transformer with peft adapter support."""


class MossImageEnginePipeline(MOSSImagePipeline, LoraBaseMixin):
    """The vendored MOSS-Image pipeline with LoRA loading on the transformer."""

    _lora_loadable_modules = ["transformer"]
    transformer_name = "transformer"

    def load_lora_weights(
        self,
        pretrained_model_name_or_path_or_dict: Any,
        adapter_name: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Load a MOSS-Image LoRA on the transformer (never fused).

        Accepts a state dict, a ``.safetensors`` path, or a directory plus
        ``weight_name`` (the offline-safe form the LoRAManager uses). Raises
        ``ValueError`` for a file that is not a MOSS-Image text-to-image LoRA.
        """
        from imference_engine.mossimage.lora_convert import (
            reject_unsupported_adapter,
            to_peft_state_dict,
        )

        source = pretrained_model_name_or_path_or_dict
        if isinstance(source, dict):
            state_dict = source
        else:
            from safetensors import safe_open
            from safetensors.torch import load_file

            weight_name = kwargs.pop("weight_name", None)
            path = os.path.join(source, weight_name) if weight_name else source
            with safe_open(path, framework="pt") as f:
                reject_unsupported_adapter(f.metadata())
            state_dict = load_file(path)
        state_dict = to_peft_state_dict(state_dict)
        # The adapter runs in the transformer's compute dtype (files come in
        # fp32 / fp16 / bf16).
        dtype = self.transformer.final_norm_video.weight.dtype
        state_dict = {k: v.to(dtype) for k, v in state_dict.items()}
        if adapter_name is None:
            from diffusers.utils import get_adapter_name
            adapter_name = get_adapter_name(self.transformer)
        self.transformer.load_lora_adapter(
            state_dict, prefix=None, adapter_name=adapter_name, _pipeline=self)
        restored = self._restore_exact_adapter(state_dict, adapter_name, dtype)
        logger.info(
            "MOSS-Image LoRA %r: %d modules adapted%s", adapter_name, len(state_dict) // 2,
            f" ({restored} tensors restored from float8)" if restored else "")

    def _restore_exact_adapter(self, state_dict: dict, adapter_name: str, dtype: Any) -> int:
        """Put the file's values back into an adapter peft created in float8.

        On an fp8-resident transformer peft builds ``lora_A`` / ``lora_B`` in
        the dtype of the layer they wrap — float8 — and copies the file's
        values INTO float8. Anything below float8's smallest step (~0.002) is
        rounded to zero: the 8-step DMD LoRA, whose up matrices sit around
        1e-4, was erased entirely (measured: 44 dB against the image WITHOUT
        the LoRA). Upcasting afterwards cannot bring the values back, so they
        are re-assigned here from the source, in the compute dtype. Returns
        the number of tensors restored (0 on a bf16 transformer)."""
        restored = 0
        for name, module in self.transformer.named_modules():
            for attr in ("lora_A", "lora_B"):
                layers = getattr(module, attr, None)
                if layers is None or adapter_name not in layers:
                    continue
                source = state_dict.get(f"{name}.{attr}.weight")
                param = layers[adapter_name].weight
                if source is None or param.dtype == dtype:
                    continue
                param.data = source.to(device=param.device, dtype=dtype)
                restored += 1
        if restored:
            # Group-offload hooks hold references to the tensors they onload —
            # the float8 ones, taken when diffusers re-applied them.
            from imference_engine.managers.lora import _refresh_group_offload
            _refresh_group_offload(self.transformer)
        return restored
