"""Gemma4 (text and multimodal) CCE patch. Adapted from transformers 5.24.1."""

# Copyright (C) 2024 Apple Inc. All Rights Reserved.

# Copyright 2024 Axolotl AI. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import MethodType
from typing import Optional, Union

import torch
import transformers
from transformers.cache_utils import Cache
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4CausalLMOutputWithPast,
)
from transformers.utils.deprecation import deprecate_kwarg

from cut_cross_entropy.transformers.utils import (
    PatchOptions,
    TransformersModelT,
    apply_lce_lm_head,
    patch_remote_model_class,
    slice_logits_to_keep,
)

_PATCH_OPTS: PatchOptions | None = None


@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def cce_forward(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    cache: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    logits_to_keep: Union[int, torch.Tensor] = 0,
    per_layer_inputs: Optional[torch.Tensor] = None,
    **kwargs,
) -> Gemma4CausalLMOutputWithPast:
    # Strip PEFT-injected return_dict so it can't leak into self.model and force a tuple return.
    kwargs.pop("return_dict", None)

    # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        per_layer_inputs=per_layer_inputs,
        use_cache=use_cache,
        logits_to_keep=logits_to_keep,
        **kwargs,
    )

    hidden_states = outputs.last_hidden_state
    loss = None
    logits = None

    # The model already sliced to logits_to_keep if it skipped positions in the KV-shared layers.
    if hidden_states.shape[1] == (input_ids if input_ids is not None else inputs_embeds).shape[1]:
        hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)

    if _PATCH_OPTS is not None and _PATCH_OPTS.use_lce(labels, self.training):
        assert labels is not None
        loss = apply_lce_lm_head(
            hidden_states,
            self.lm_head,
            labels,
            _PATCH_OPTS,
            softcap=self.config.final_logit_softcapping,
            **kwargs,
        )
    else:
        logits = self.lm_head(hidden_states)
        if self.config.final_logit_softcapping is not None:
            logits = logits / self.config.final_logit_softcapping
            logits = torch.tanh(logits)
            logits = logits * self.config.final_logit_softcapping

        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                **kwargs,
            )

    return Gemma4CausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        shared_kv_states=outputs.shared_kv_states,
        router_logits=outputs.router_logits,
    )


@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def cce_forward_multimodal(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    pixel_values: Optional[torch.FloatTensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    input_features: Optional[torch.FloatTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    input_features_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    image_position_ids: Optional[torch.LongTensor] = None,
    video_position_ids: Optional[torch.LongTensor] = None,
    num_frames_per_video: Optional[torch.LongTensor] = None,
    cache: Optional[Union[list[torch.FloatTensor], Cache]] = None,
    mm_token_type_ids: Optional[torch.LongTensor] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    logits_to_keep: Union[int, torch.Tensor] = 0,
    per_layer_inputs: Optional[torch.Tensor] = None,
    mm_encoder_outputs: Optional[dict[str, BaseModelOutputWithPooling]] = None,
    **lm_kwargs,
) -> Gemma4CausalLMOutputWithPast:
    # Strip PEFT-injected return_dict so it doesn't collide with the explicit return_dict=True below.
    lm_kwargs.pop("return_dict", None)

    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,
        input_features=input_features,
        attention_mask=attention_mask,
        input_features_mask=input_features_mask,
        position_ids=position_ids,
        cache=cache,
        mm_token_type_ids=mm_token_type_ids,
        inputs_embeds=inputs_embeds,
        per_layer_inputs=per_layer_inputs,
        labels=labels,
        use_cache=use_cache,
        image_position_ids=image_position_ids,
        video_position_ids=video_position_ids,
        num_frames_per_video=num_frames_per_video,
        mm_encoder_outputs=mm_encoder_outputs,
        logits_to_keep=logits_to_keep,
        return_dict=True,
        **lm_kwargs,
    )

    hidden_states = outputs.last_hidden_state
    loss = None
    logits = None

    # The model already sliced to logits_to_keep if it skipped positions in the KV-shared layers.
    if hidden_states.shape[1] == (input_ids if input_ids is not None else inputs_embeds).shape[1]:
        hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)

    if _PATCH_OPTS is not None and _PATCH_OPTS.use_lce(labels, self.training):
        assert labels is not None
        loss = apply_lce_lm_head(
            hidden_states,
            self.lm_head,
            labels,
            _PATCH_OPTS,
            softcap=getattr(self.config.get_text_config(), "final_logit_softcapping", None),
            **lm_kwargs,
        )
    else:
        logits = self.lm_head(hidden_states)
        if (
            final_logit_softcapping := self.config.get_text_config().final_logit_softcapping
        ) is not None:
            logits = logits / final_logit_softcapping
            logits = torch.tanh(logits)
            logits = logits * final_logit_softcapping

        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.get_text_config().vocab_size,
                **lm_kwargs,
            )

    return Gemma4CausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        audio_outputs=outputs.audio_outputs,
        shared_kv_states=outputs.shared_kv_states,
        router_logits=outputs.router_logits,
    )


def patch_gemma4_text(
    maybe_model: TransformersModelT | str | transformers.PretrainedConfig,
    patch_options: PatchOptions,
    remote_model_id: str | None = None,
) -> TransformersModelT | None:
    global _PATCH_OPTS
    _PATCH_OPTS = patch_options

    if remote_model_id is not None:
        patch_remote_model_class(
            remote_model_id=remote_model_id,
            class_name="Gemma4ForCausalLM",
            patch_fn=cce_forward,
        )
        return None

    from transformers.models.gemma4 import modeling_gemma4

    if isinstance(maybe_model, transformers.PreTrainedModel):
        assert isinstance(maybe_model, modeling_gemma4.Gemma4ForCausalLM), (
            f"Expected a Gemma4ForCausalLM model. Got {type(maybe_model)}."
        )
        maybe_model.forward = MethodType(cce_forward, maybe_model)
        return maybe_model

    modeling_gemma4.Gemma4ForCausalLM.forward = cce_forward
    return None


def patch_gemma4(
    maybe_model: TransformersModelT | str | transformers.PretrainedConfig,
    patch_options: PatchOptions,
    remote_model_id: str | None = None,
) -> TransformersModelT | None:
    global _PATCH_OPTS
    _PATCH_OPTS = patch_options

    if remote_model_id is not None:
        patch_remote_model_class(
            remote_model_id=remote_model_id,
            class_name="Gemma4ForConditionalGeneration",
            patch_fn=cce_forward_multimodal,
        )
        return None

    from transformers.models.gemma4 import modeling_gemma4

    if isinstance(maybe_model, transformers.PreTrainedModel):
        assert isinstance(maybe_model, modeling_gemma4.Gemma4ForConditionalGeneration), (
            f"Expected a Gemma4ForConditionalGeneration model. Got {type(maybe_model)}."
        )
        maybe_model.forward = MethodType(cce_forward_multimodal, maybe_model)
        return maybe_model

    modeling_gemma4.Gemma4ForConditionalGeneration.forward = cce_forward_multimodal
    return None
