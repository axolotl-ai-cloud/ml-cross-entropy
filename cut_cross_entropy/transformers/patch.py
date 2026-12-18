# Copyright (C) 2024 Apple Inc. All Rights Reserved.
import importlib
import inspect
import warnings
from typing import overload

from transformers import PretrainedConfig, PreTrainedModel

from cut_cross_entropy.cce_utils import LinearCrossEntropyImpl
from cut_cross_entropy.linear_cross_entropy import LCE_IMPL_DEFAULT

from .utils import PatchOptions, TransformersModelT

AXOLOTL_CCE_FORK = 1

PATCH_FNS = {
    "afmoe": ("cut_cross_entropy.transformers.afmoe", "patch_afmoe"),
    "apertus": ("cut_cross_entropy.transformers.apertus", "patch_apertus"),
    "arcee": ("cut_cross_entropy.transformers.arcee", "patch_arcee"),
    "beam": ("cut_cross_entropy.transformers.beam", "patch_beam"),
    "cohere": ("cut_cross_entropy.transformers.cohere", "patch_cohere"),
    "cohere2": ("cut_cross_entropy.transformers.cohere", "patch_cohere2"),
    "cohere2_moe": ("cut_cross_entropy.transformers.cohere2_moe", "patch_cohere2_moe"),
    "cohere2_vision": ("cut_cross_entropy.transformers.cohere2_vision", "patch_cohere2_vision"),
    "cohere_compass": ("cut_cross_entropy.transformers.cohere_compass", "patch_cohere_compass"),
    "cohere_compass_text": (
        "cut_cross_entropy.transformers.cohere_compass",
        "patch_cohere_compass_text",
    ),
    "deepseek_v2": ("cut_cross_entropy.transformers.deepseek_v2", "patch_deepseek_v2"),
    "deepseek_v3": ("cut_cross_entropy.transformers.deepseek_v3", "patch_deepseek_v3"),
    "deepseek_v4": ("cut_cross_entropy.transformers.deepseek_v4", "patch_deepseek_v4"),
    "exaone4": ("cut_cross_entropy.transformers.exaone4", "patch_exaone4"),
    "exaone4_5": ("cut_cross_entropy.transformers.exaone4_5", "patch_exaone4_5"),
    "exaone_moe": ("cut_cross_entropy.transformers.exaone_moe", "patch_exaone_moe"),
    "falcon_h1": ("cut_cross_entropy.transformers.falcon_h1", "patch_falcon_h1"),
    "gemma": ("cut_cross_entropy.transformers.gemma", "patch_gemma"),
    "gemma2": ("cut_cross_entropy.transformers.gemma3", "patch_gemma2"),
    "gemma3": ("cut_cross_entropy.transformers.gemma3", "patch_gemma3"),
    "gemma3_text": ("cut_cross_entropy.transformers.gemma3", "patch_gemma3_text"),
    "gemma3n": ("cut_cross_entropy.transformers.gemma3n", "patch_gemma3n"),
    "gemma3n_text": ("cut_cross_entropy.transformers.gemma3n", "patch_gemma3n_text"),
    "gemma4": ("cut_cross_entropy.transformers.gemma4", "patch_gemma4"),
    "gemma4_text": ("cut_cross_entropy.transformers.gemma4", "patch_gemma4_text"),
    "gemma4_unified": ("cut_cross_entropy.transformers.gemma4_unified", "patch_gemma4_unified"),
    "gemma4_unified_text": (
        "cut_cross_entropy.transformers.gemma4_unified",
        "patch_gemma4_unified_text",
    ),
    "glm": ("cut_cross_entropy.transformers.glm4", "patch_glm"),
    "glm4": ("cut_cross_entropy.transformers.glm4", "patch_glm4"),
    "glm4_moe": ("cut_cross_entropy.transformers.glm4", "patch_glm4_moe"),
    "glm4_moe_lite": ("cut_cross_entropy.transformers.glm4_moe_lite", "patch_glm4_moe_lite"),
    "glm_moe_dsa": ("cut_cross_entropy.transformers.glm_moe_dsa", "patch_glm_moe_dsa"),
    "glm5_next": ("cut_cross_entropy.transformers.glm5_next", "patch_glm5_next"),
    "glm46v": ("cut_cross_entropy.transformers.glm46v", "patch_glm46v"),
    "glm4v": ("cut_cross_entropy.transformers.glm4v", "patch_glm4v"),
    "glm_image": ("cut_cross_entropy.transformers.glm_image", "patch_glm_image"),
    "glm4v_moe": ("cut_cross_entropy.transformers.glm4v", "patch_glm4v_moe"),
    "gpt_oss": ("cut_cross_entropy.transformers.gpt_oss", "patch_gpt_oss"),
    "granite": ("cut_cross_entropy.transformers.granite", "patch_granite"),
    "granitemoe": ("cut_cross_entropy.transformers.granitemoe", "patch_granitemoe"),
    "granitemoeshared": ("cut_cross_entropy.transformers.granitemoe", "patch_granitemoeshared"),
    "granitemoehybrid": ("cut_cross_entropy.transformers.granitemoe", "patch_granitemoehybrid"),
    "granite_docling": ("cut_cross_entropy.transformers.granite_docling", "patch_granite_docling"),
    "hunyuan_v1_dense": ("cut_cross_entropy.transformers.hunyuan_v1", "patch_hunyuan_v1_dense"),
    "hunyuan_v1_moe": ("cut_cross_entropy.transformers.hunyuan_v1", "patch_hunyuan_v1_moe"),
    "inkling2": ("cut_cross_entropy.transformers.inkling2", "patch_inkling2"),
    "inkling2_text": ("cut_cross_entropy.transformers.inkling2", "patch_inkling2_text"),
    "inkling2_loop": ("cut_cross_entropy.transformers.inkling2_loop", "patch_inkling2_loop"),
    "inkling2_loop_text": (
        "cut_cross_entropy.transformers.inkling2_loop",
        "patch_inkling2_loop_text",
    ),
    "internvl": ("cut_cross_entropy.transformers.internvl", "patch_internvl"),
    "kimi_linear": ("cut_cross_entropy.transformers.kimi_linear", "patch_kimi_linear"),
    "lfm2": ("cut_cross_entropy.transformers.lfm2", "patch_lfm2"),
    "lfm2_moe": ("cut_cross_entropy.transformers.lfm2_moe", "patch_lfm2_moe"),
    "lfm2_vl": ("cut_cross_entropy.transformers.lfm2_vl", "patch_lfm2_vl"),
    "lfm3": ("cut_cross_entropy.transformers.lfm3", "patch_lfm3"),
    "lfm3_vl": ("cut_cross_entropy.transformers.lfm3_vl", "patch_lfm3_vl"),
    "llama": ("cut_cross_entropy.transformers.llama", "patch_llama"),
    "llama4": ("cut_cross_entropy.transformers.llama4", "patch_llama4"),
    "llava": ("cut_cross_entropy.transformers.llava", "patch_llava"),
    "llama4_text": ("cut_cross_entropy.transformers.llama4", "patch_llama4_text"),
    "minimax": ("cut_cross_entropy.transformers.minimax", "patch_minimax"),
    "minicpm_ocr": ("cut_cross_entropy.transformers.minicpmv4_6", "patch_minicpm_ocr"),
    "minicpmv4_6": ("cut_cross_entropy.transformers.minicpmv4_6", "patch_minicpmv4_6"),
    "minicpmv4_7": ("cut_cross_entropy.transformers.minicpmv4_6", "patch_minicpmv4_7"),
    "minimax_m2": ("cut_cross_entropy.transformers.minimax_m2", "patch_minimax_m2"),
    "ministral": ("cut_cross_entropy.transformers.ministral3", "patch_ministral"),
    "ministral3": ("cut_cross_entropy.transformers.ministral3", "patch_ministral3"),
    "mistral": ("cut_cross_entropy.transformers.mistral", "patch_mistral"),
    "mistral3": ("cut_cross_entropy.transformers.mistral3", "patch_mistral3"),
    "mistral4": ("cut_cross_entropy.transformers.mistral4", "patch_mistral4"),
    "mistral5_nemochonk": (
        "cut_cross_entropy.transformers.mistral5_nemochonk",
        "patch_mistral5_nemochonk",
    ),
    "mistral5_nemochonk_text": (
        "cut_cross_entropy.transformers.mistral5_nemochonk",
        "patch_mistral5_nemochonk_text",
    ),
    "mistral_large4": ("cut_cross_entropy.transformers.mistral_large4", "patch_mistral_large4"),
    "mixtral": ("cut_cross_entropy.transformers.mixtral", "patch_mixtral"),
    "mllama": ("cut_cross_entropy.transformers.mllama", "patch_mllama"),
    "mllama_text_model": ("cut_cross_entropy.transformers.mllama", "patch_mllama"),
    "muse_glimmer": ("cut_cross_entropy.transformers.muse_glimmer", "patch_muse_glimmer"),
    "nemotron": ("cut_cross_entropy.transformers.nemotron", "patch_nemotron"),
    "nemotron_h": ("cut_cross_entropy.transformers.nemotron_h", "patch_nemotron_h"),
    "olmo": ("cut_cross_entropy.transformers.olmo3", "patch_olmo"),
    "olmo2": ("cut_cross_entropy.transformers.olmo3", "patch_olmo2"),
    "olmo3": ("cut_cross_entropy.transformers.olmo3", "patch_olmo3"),
    "olmoe": ("cut_cross_entropy.transformers.olmoe", "patch_olmoe"),
    "paligemma": ("cut_cross_entropy.transformers.paligemma", "patch_paligemma"),
    "phi": ("cut_cross_entropy.transformers.phi", "patch_phi"),
    "phi3": ("cut_cross_entropy.transformers.phi3", "patch_phi3"),
    "phi4_multimodal": ("cut_cross_entropy.transformers.phi4_multimodal", "patch_phi4_multimodal"),
    "qwen2": ("cut_cross_entropy.transformers.qwen2", "patch_qwen2"),
    "qwen2_moe": ("cut_cross_entropy.transformers.qwen2_moe", "patch_qwen2_moe"),
    "qwen2_vl": ("cut_cross_entropy.transformers.qwen2_vl", "patch_qwen2_vl"),
    "qwen2_5_vl": ("cut_cross_entropy.transformers.qwen2_5_vl", "patch_qwen2_5_vl"),
    "qwen3": ("cut_cross_entropy.transformers.qwen3", "patch_qwen3"),
    "qwen3_5": ("cut_cross_entropy.transformers.qwen3_5", "patch_qwen3_5"),
    "qwen3_5_text": ("cut_cross_entropy.transformers.qwen3_5", "patch_qwen3_5_text"),
    "qwen3_5_moe": ("cut_cross_entropy.transformers.qwen3_5_moe", "patch_qwen3_5_moe"),
    "qwen3_5_moe_text": ("cut_cross_entropy.transformers.qwen3_5_moe", "patch_qwen3_5_moe_text"),
    "qwen3_moe": ("cut_cross_entropy.transformers.qwen3_moe", "patch_qwen3_moe"),
    "qwen3_vl": ("cut_cross_entropy.transformers.qwen3_vl", "patch_qwen3_vl"),
    "qwen3_vl_moe": ("cut_cross_entropy.transformers.qwen3_vl", "patch_qwen3_vl_moe"),
    "qwen3_next": ("cut_cross_entropy.transformers.qwen3_next", "patch_qwen3_next"),
    "qwen4_exp": ("cut_cross_entropy.transformers.qwen4_exp", "patch_qwen4_exp"),
    "qwen4_exp_text": ("cut_cross_entropy.transformers.qwen4_exp", "patch_qwen4_exp_text"),
    "smollm3": ("cut_cross_entropy.transformers.smollm3", "patch_smollm3"),
    "smolvlm": ("cut_cross_entropy.transformers.smolvlm", "patch_smolvlm"),
    "seed_oss": ("cut_cross_entropy.transformers.seed_oss", "patch_seed_oss"),
    "step3p5": ("cut_cross_entropy.transformers.step3p5", "patch_step3p5"),
    "step3p7": ("cut_cross_entropy.transformers.step3p7", "patch_step3p7"),
    "voxtral": ("cut_cross_entropy.transformers.voxtral", "patch_voxtral"),
}


def _get_patch_fn(model_type: str):
    """Lazy import of patch function.

    Backward compatible: if PATCH_FNS[model_type] is already a callable
    (e.g. set by a downstream library), return it directly. If it's a
    tuple, lazy import it via importlib.
    """
    if model_type not in PATCH_FNS:
        raise RuntimeError(f"Unknown model type {model_type}")

    patch_spec = PATCH_FNS[model_type]

    # Backward compatibility: if already a callable, return directly
    if callable(patch_spec):
        return patch_spec

    # New API: tuple of (module_path, function_name)
    module_path, fn_name = patch_spec

    try:
        module = importlib.import_module(module_path)
        patch_fn = getattr(module, fn_name)
        # Cache the imported function for subsequent calls
        PATCH_FNS[model_type] = patch_fn
        return patch_fn
    except (ImportError, AttributeError) as e:
        raise ValueError(
            f"CCE cannot import {model_type}. "
            f"Please ensure your transformers version supports {model_type}. Error: {e}"
        )


@overload
def cce_patch(
    model_type_or_model: str | PretrainedConfig,
    impl: str | LinearCrossEntropyImpl = LCE_IMPL_DEFAULT,
    reduction: str = "mean",
    filter_eps: float | str | None = "auto",
    accum_e_fp32: bool = False,
    accum_c_fp32: bool = False,
    filter_e_grad: bool = True,
    filter_c_grad: bool = True,
    train_only: bool = False,
    c_grad_chunk_size: int = 0,
) -> None: ...


@overload
def cce_patch(
    model_type_or_model: TransformersModelT,
    impl: str | LinearCrossEntropyImpl = LCE_IMPL_DEFAULT,
    reduction: str = "mean",
    filter_eps: float | str | None = "auto",
    accum_e_fp32: bool = False,
    accum_c_fp32: bool = False,
    filter_e_grad: bool = True,
    filter_c_grad: bool = True,
    train_only: bool = False,
    c_grad_chunk_size: int = 0,
) -> TransformersModelT: ...


def cce_patch(
    model_type_or_model: str | TransformersModelT | PretrainedConfig,
    impl: str | LinearCrossEntropyImpl = LCE_IMPL_DEFAULT,
    reduction: str = "mean",
    filter_eps: float | str | None = "auto",
    accum_e_fp32: bool = False,
    accum_c_fp32: bool = False,
    filter_e_grad: bool = True,
    filter_c_grad: bool = True,
    train_only: bool = False,
    remote_model_id: str | None = None,
    c_grad_chunk_size: int = 0,
) -> TransformersModelT | None:
    if isinstance(impl, LinearCrossEntropyImpl):
        impl = impl.name.lower()

    if impl not in (v.name.lower() for v in LinearCrossEntropyImpl):
        raise ValueError(f"Unknown {impl=}")

    if not isinstance(c_grad_chunk_size, int) or c_grad_chunk_size < 0 or c_grad_chunk_size % 128:
        raise ValueError("c_grad_chunk_size must be zero or a positive multiple of 128")
    if c_grad_chunk_size:
        if impl == "torch_compile":
            raise ValueError("c_grad_chunk_size is only supported by CCE implementations")
        if not accum_c_fp32:
            raise ValueError("c_grad_chunk_size requires accum_c_fp32=True")

    if isinstance(model_type_or_model, PreTrainedModel):
        if hasattr(model_type_or_model, "config"):
            model_type = model_type_or_model.config.model_type
        else:
            raise ValueError(
                "model_type_or_model is a PreTrainedModel but does not have a config attribute"
            )
    elif isinstance(model_type_or_model, PretrainedConfig):
        model_type = model_type_or_model.model_type
    else:
        model_type = model_type_or_model

    patch_options = PatchOptions(
        impl=impl,
        reduction=reduction,
        filter_eps=filter_eps,
        accum_e_fp32=accum_e_fp32,
        accum_c_fp32=accum_c_fp32,
        filter_e_grad=filter_e_grad,
        filter_c_grad=filter_c_grad,
        train_only=train_only,
        c_grad_chunk_size=c_grad_chunk_size,
    )

    patch_fn = _get_patch_fn(model_type)

    # Check if patch_fn supports remote_model_id parameter
    sig = inspect.signature(patch_fn)
    if "remote_model_id" in sig.parameters:
        if remote_model_id is None:
            return patch_fn(model_type_or_model, patch_options, None)
        try:
            return patch_fn(model_type_or_model, patch_options, remote_model_id)
        except ImportError as remote_error:
            # Remote code can lag behind transformers (removed APIs, missing deps); don't let it
            # block patching the native class.
            try:
                result = patch_fn(model_type_or_model, patch_options, None)
            except ImportError:
                # No native class to fall back to.
                raise remote_error
            warnings.warn(
                f"Could not load the remote code for {remote_model_id} ({remote_error!r}). "
                f"Patched the native transformers {model_type} class instead."
            )
            return result
    else:
        return patch_fn(model_type_or_model, patch_options)
