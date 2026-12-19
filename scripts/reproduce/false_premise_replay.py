"""Reuse the image prefix when scoring several questions about one image."""

from copy import copy
from dataclasses import dataclass, field
from os import PathLike, fspath

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache, DynamicLayer

from replay_generation import (
    _instruction_text_slice,
    _replay,
    _retain_image_attention,
    attention_backend,
)
from sweep_common import Generation


_SUPPORTED_MODELS = {"llava", "llavaonevision1_5", "qwen3_vl"}
_TEXT_FIELDS = {"input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"}


@dataclass
class _ImagePrefix:
    """Image-prefill states and image-only logit-lens outputs for one cached prefix."""

    path: str
    inputs: dict
    hidden: tuple
    cache: DynamicCache
    rope_deltas: torch.Tensor | None
    lens_cache: dict = field(default_factory=dict)


def _tensors_equal(first, second):
    if first.keys() != second.keys():
        return False
    checks = []
    for key, previous in first.items():
        current = second[key]
        if (
            previous.shape != current.shape
            or previous.dtype != current.dtype
            or previous.device != current.device
        ):
            return False
        checks.append((previous == current).all())
    return bool(torch.stack(checks).all())


def _fork(cache):
    # The supported DynamicLayer updates assign freshly concatenated key/value
    # tensors. Shallow copies share the immutable prefix without copying it.
    fork = copy(cache)
    fork.layers = [copy(layer) for layer in cache.layers]
    return fork


class ImagePrefixReplay:
    """Cache one image prefix for one wrapper and scoring thread.

    Reuse requires the same processed pixels, prefix tokens, and input
    metadata. Standard non-offloaded DynamicLayer KV appends leave the source
    tensors intact. Other cache layouts use full replay.
    """

    def __init__(self, wrapper):
        self.wrapper = wrapper
        self.prefix = None
        self.prefix_runs = 0
        self.cache_hits = 0
        self.fallbacks = 0

    def _fallback(self, inputs, ids, question):
        self.fallbacks += 1
        return _replay(self.wrapper, inputs, ids, question)

    @torch.inference_mode()
    def __call__(self, image, question, ids):
        wrapper = self.wrapper
        inner = wrapper.model.model
        ids = list(ids)
        inputs = wrapper._build_inputs(image, question)
        prompt_ids = inputs["input_ids"]
        if not ids:
            raise ValueError("Prefix replay requires at least one response token")
        if (
            not isinstance(image, (str, PathLike))
            or wrapper.model.training
            or wrapper.model.config.model_type not in _SUPPORTED_MODELS
            or prompt_ids.shape[0] != 1
            or "pixel_values" not in inputs
            or any(not torch.is_tensor(value) for value in inputs.values())
        ):
            return self._fallback(inputs, ids, question)

        image_start, image_end = wrapper._image_token_span(prompt_ids[0])
        prefix_size = image_end + 1
        prompt_size = prompt_ids.shape[1]
        remaining_prompt = prompt_size - prefix_size
        if remaining_prompt <= 0:
            # No prompt query would be left to score the first response token.
            return self._fallback(inputs, ids, question)

        path = fspath(image)
        # Include any text before the image in the equality check.
        prefix_inputs = {
            key: value[:, :prefix_size] if key in _TEXT_FIELDS else value
            for key, value in inputs.items()
            if key != "position_ids"
        }
        with attention_backend(wrapper, "eager"):
            prefix = self.prefix
            if prefix is None or prefix.path != path or not _tensors_equal(prefix.inputs, prefix_inputs):
                self.prefix = None
                output = inner(
                    **prefix_inputs,
                    use_cache=True,
                    output_hidden_states=True,
                    output_attentions=False,
                    return_dict=True,
                )
                cache = output.past_key_values
                if (
                    type(cache) is not DynamicCache
                    or cache.offloading
                    or cache.get_seq_length() != prefix_size
                    or not all(type(layer) is DynamicLayer for layer in cache.layers)
                ):
                    return self._fallback(inputs, ids, question)
                prefix = _ImagePrefix(
                    path,
                    {key: value.clone() for key, value in prefix_inputs.items()},
                    output.hidden_states,
                    cache,
                    getattr(output, "rope_deltas", None),
                )
                self.prefix = prefix
                self.prefix_runs += 1
            else:
                self.cache_hits += 1

            response = prompt_ids.new_tensor(ids).view(1, -1)
            suffix_inputs = {"input_ids": torch.cat((prompt_ids[:, prefix_size:], response), dim=1)}
            for key in ("attention_mask", "token_type_ids", "mm_token_type_ids"):
                if key in inputs:
                    mask = inputs[key]
                    if key != "attention_mask":
                        mask = mask[:, prefix_size:]
                    suffix_inputs[key] = F.pad(mask, (0, len(ids)), value=int(key == "attention_mask"))
            # Suffix queries keep absolute positions and attend to the stored image keys.
            positions = torch.arange(prefix_size, prompt_size + len(ids), device=prompt_ids.device)
            first_query = remaining_prompt - 1
            has_deltas = hasattr(inner, "rope_deltas")
            old_deltas = inner.rope_deltas if has_deltas else None
            try:
                if has_deltas:
                    # Qwen stores the multimodal RoPE offset on the model between forwards.
                    inner.rope_deltas = prefix.rope_deltas
                with _retain_image_attention(wrapper, [(first_query, image_start, image_end)]):
                    output = inner(
                        **suffix_inputs,
                        past_key_values=_fork(prefix.cache),
                        cache_position=positions,
                        use_cache=True,
                        output_hidden_states=True,
                        output_attentions=True,
                        return_dict=True,
                    )
            finally:
                if has_deltas:
                    inner.rope_deltas = old_deltas

        hidden = torch.stack([layer[0, first_query:] for layer in output.hidden_states], dim=1)
        attention = torch.stack([layer[0] for layer in output.attentions], dim=1)
        if hidden.shape[0] != len(ids) + 1 or attention.shape[0] != len(ids) + 1:
            raise RuntimeError("Prefix replay states do not align with the response tokens")
        prompt = tuple(
            torch.cat((before[0], after[0, :remaining_prompt]), dim=0)
            for before, after in zip(prefix.hidden, output.hidden_states, strict=True)
        )
        tokenizer = wrapper.processor.tokenizer
        return Generation(
            answer=tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
            ids=ids,
            image_start=image_start,
            image_end=image_end,
            prompt=prompt,
            predictive_hidden=hidden[:-1],
            predictive_attention=attention[:-1],
            replay_last=None,
            final_state=(hidden[-1], attention[-1]),
            instruction_text=_instruction_text_slice(
                tokenizer,
                prompt_ids[0, prefix_size:].tolist(),
                prefix_size,
                question,
            ),
            prompt_ids=prompt_ids[0].tolist(),
            image_lens_cache=prefix.lens_cache,
        )
