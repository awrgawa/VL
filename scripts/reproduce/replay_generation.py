"""Extract decoder features for response IDs supplied by the evaluation runner.

Caption, POPE, and natural-prompt runs replay generated IDs for scoring.
Teacher-forcing runs supply identical response IDs across prompts. Both
paths return prompt states, predictor and emitted states, and the image
attention mass needed for SVAR.
"""

import sys
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
from functools import wraps

import torch
import torch.nn.functional as F

from sweep_common import Generation


@contextmanager
def attention_backend(wrapper, backend):
    """Temporarily switch the text decoder for generation or eager scoring.

    The single-runner wrapper owns the model while its attention class or
    configuration is temporarily modified.
    """
    if backend not in {"eager", "sdpa"}:
        raise ValueError(f"Unsupported attention backend: {backend}")

    decoder = wrapper.model.model.language_model
    config = decoder.config
    saved_backend = config._attn_implementation
    # The pinned OneVision model chooses separate attention classes at construction.
    # Both classes use the same parameters; temporarily change only the implementation.
    attention = [layer.self_attn for layer in decoder.layers]
    module = sys.modules[type(attention[0]).__module__]
    implementations = getattr(module, "LLaVAOneVision1_5_ATTENTION_CLASSES", None)
    saved_classes = []
    try:
        if implementations is not None:
            for layer in attention:
                saved_classes.append((layer, type(layer)))
                layer.__class__ = implementations[backend]
        config._attn_implementation = backend
        yield
    finally:
        for layer, original_class in saved_classes:
            layer.__class__ = original_class
        config._attn_implementation = saved_backend


@contextmanager
def _retain_image_attention(wrapper, spans):
    """Retain one float32 image-attention sum per query and decoder layer.

    Each batch span carries the first query row and inclusive image key bounds.
    The native eager forward still computes the attention output normally.
    """
    decoder = wrapper.model.model.language_model
    original_forwards = []
    missing = object()

    def reduce_attention(original):
        @wraps(original)
        def forward(*args, **kwargs):
            result = original(*args, **kwargs)
            weights = result[1]
            if weights is None or weights.ndim != 4:
                raise RuntimeError("Eager replay did not produce decoder self-attention probabilities")
            mass = tuple(
                weights[i, :, query:, image_start:image_end + 1].sum(dim=(0, 2), dtype=torch.float32)
                for i, (query, image_start, image_end) in enumerate(spans)
            )
            return (result[0], mass, *result[2:])

        return forward

    try:
        for layer in decoder.layers:
            attention = layer.self_attn
            original_forwards.append((attention, vars(attention).get("forward", missing)))
            # Transformers 4.57 records attention inside forward, before post-forward hooks.
            attention.forward = reduce_attention(attention.forward)
        yield
    finally:
        for attention, original in original_forwards:
            if original is missing:
                del attention.forward
            else:
                attention.forward = original


@torch.inference_mode()
def _replay(wrapper, inputs, ids, question):
    prompt_ids = inputs["input_ids"]
    if prompt_ids.shape[0] != 1:
        raise ValueError("Caption replay expects one unpadded prompt")
    if not ids:
        raise ValueError("Caption replay requires at least one generated token")

    prompt_length = prompt_ids.shape[1]
    image_start, image_end = wrapper._image_token_span(prompt_ids[0])
    response_ids = prompt_ids.new_tensor(ids).view(1, -1)
    replay_inputs = dict(inputs)
    replay_inputs["input_ids"] = torch.cat((prompt_ids, response_ids), dim=1)
    # Let the multimodal model derive the full-length position IDs.
    replay_inputs.pop("position_ids", None)
    for key in ("attention_mask", "token_type_ids", "mm_token_type_ids"):
        if key in replay_inputs:
            fill = 1 if key == "attention_mask" else 0
            replay_inputs[key] = F.pad(replay_inputs[key], (0, len(ids)), value=fill)

    first_query = prompt_length - 1
    with attention_backend(wrapper, "eager"), _retain_image_attention(
        wrapper, [(first_query, image_start, image_end)],
    ):
        # The inner model computes the same multimodal states without full-sequence LM logits.
        output = wrapper.model.model(
            **replay_inputs, use_cache=False, output_hidden_states=True,
            output_attentions=True, return_dict=True,
        )
    hidden = torch.stack([layer[0, first_query:] for layer in output.hidden_states], dim=1)
    attention = torch.stack([layer[0] for layer in output.attentions], dim=1)
    if hidden.shape[0] != len(ids) + 1 or attention.shape[0] != len(ids) + 1:
        raise RuntimeError("Replay states do not align with the generated token positions")

    answer = wrapper.processor.tokenizer.decode(
        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False,
    )
    instruction_text = _instruction_text_slice(wrapper.processor.tokenizer,
                                               prompt_ids[0, image_end + 1:].tolist(),
                                               image_end + 1, question)
    # The last prompt state predicts response token 0. Every later state belongs
    # one step later in emitted-token indexing, including the final generated token.
    return Generation(
        answer=answer,
        ids=ids,
        image_start=image_start,
        image_end=image_end,
        prompt=tuple(layer[0, :prompt_length] for layer in output.hidden_states),
        predictive_hidden=hidden[:-1],
        predictive_attention=attention[:-1],
        replay_last=None,
        final_state=(hidden[-1], attention[-1]),
        instruction_text=instruction_text,
        prompt_ids=prompt_ids[0].tolist(),
    )


def _instruction_text_slice(tokenizer, suffix, offset, question):
    # Keep only tokens overlapping the literal instruction, including tokenized
    # leading whitespace, while omitting image-end and assistant role markers.
    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    text = decode(suffix)
    start = text.find(question)
    if start < 0 or not question:
        return None
    boundaries = [0, *(len(decode(suffix[:i])) for i in range(1, len(suffix) + 1))]
    if boundaries != sorted(boundaries):
        return None
    first = bisect_right(boundaries, start) - 1
    stop = bisect_left(boundaries, start + len(question))
    return slice(offset + first, offset + stop) if first < stop else None


@torch.inference_mode()
def replay_image(wrapper, image, question, ids):
    """Extract detector inputs for one image and a supplied causal response."""
    return _replay(wrapper, wrapper._build_inputs(image, question), list(ids), question)


@torch.inference_mode()
def replay_images(wrapper, images, questions, responses):
    """Replay image/prompt and response batches and return results in input order.

    Left padding is removed from returned prompt states and image bounds.
    The batched kernels may round differently from single-image replay.
    """
    from reuse_vision import deduplicate_vision

    if not images or len(images) != len(questions) or len(images) != len(responses) or any(not ids for ids in responses):
        raise ValueError("Supply one prompt and one nonempty response for each image")
    if len(images) == 1:
        return [replay_image(wrapper, images[0], questions[0], responses[0])]
    examples = [wrapper._build_inputs(image, question) for image, question in zip(images, questions)]
    if any(row.keys() != examples[0].keys() for row in examples):
        raise ValueError("Processor outputs differ within the replay batch")

    tokenizer = wrapper.processor.tokenizer
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Model tokenizer supplies neither PAD nor EOS")
    prompt_sizes = [row["input_ids"].shape[1] for row in examples]
    lengths = [prompt + len(ids) for prompt, ids in zip(prompt_sizes, responses)]
    width = max(lengths)
    pads = [width - length for length in lengths]
    spans = []
    image_spans = []
    for row, prompt, pad_size in zip(examples, prompt_sizes, pads):
        start, end = wrapper._image_token_span(row["input_ids"][0])
        spans.append((pad_size + prompt - 1, pad_size + start, pad_size + end))
        image_spans.append((start, end))

    inputs = {}
    for key in examples[0]:
        tensors = [row[key] for row in examples]
        if key == "position_ids":
            continue
        if key == "input_ids":
            tensors = [torch.cat((tensor, tensor.new_tensor(ids).view(1, -1)), dim=1)
                       for tensor, ids in zip(tensors, responses)]
            tensors = [F.pad(tensor, (size, 0), value=pad_id) for tensor, size in zip(tensors, pads)]
        if key in {"attention_mask", "token_type_ids", "mm_token_type_ids"}:
            fill = 1 if key == "attention_mask" else 0
            tensors = [F.pad(F.pad(tensor, (0, len(ids)), value=fill), (size, 0))
                       for tensor, ids, size in zip(tensors, responses, pads)]
        inputs[key] = torch.cat(tensors)
    if "attention_mask" not in inputs:
        inputs["attention_mask"] = torch.arange(width, device=inputs["input_ids"].device)[None, :] >= torch.as_tensor(
            pads, device=inputs["input_ids"].device,
        )[:, None]
    if wrapper.model.config.model_type == "llava":
        inputs["position_ids"] = inputs["attention_mask"].long().cumsum(-1).sub(1).clamp_min(0)

    with deduplicate_vision(wrapper, images), attention_backend(wrapper, "eager"), _retain_image_attention(wrapper, spans):
        output = wrapper.model.model(**inputs, use_cache=False, output_hidden_states=True,
                                     output_attentions=True, return_dict=True)
    result = []
    for i, (question, ids, start_idx, span, image_span) in enumerate(
        zip(questions, responses, pads, spans, image_spans),
    ):
        query, _, _ = span
        image_start, image_end = image_span
        hidden = torch.stack([layer[i, query:] for layer in output.hidden_states], dim=1)
        attention = torch.stack([layer[i] for layer in output.attentions], dim=1)
        if hidden.shape[0] != len(ids) + 1 or attention.shape[0] != len(ids) + 1:
            raise RuntimeError("Replay states do not align with the batched token positions")
        literal = examples[i]["input_ids"][0, image_end + 1:].tolist()
        result.append(Generation(
            answer=tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
            ids=ids, image_start=image_start, image_end=image_end,
            prompt=tuple(layer[i, start_idx:query + 1] for layer in output.hidden_states),
            predictive_hidden=hidden[:-1], predictive_attention=attention[:-1], replay_last=None,
            final_state=(hidden[-1], attention[-1]),
            instruction_text=_instruction_text_slice(tokenizer, literal, image_end + 1, question),
            prompt_ids=examples[i]["input_ids"][0].tolist(),
        ))
    return result


@torch.inference_mode()
def generate_image(wrapper, image, question, *, max_tokens, decoding, temperature=0.1):
    """Generate a response with SDPA and score its states in one eager pass."""
    inputs = wrapper._build_inputs(image, question)
    kwargs = {"do_sample": decoding == "sample", "num_beams": 1}
    if decoding == "sample":
        kwargs["temperature"] = temperature
    with attention_backend(wrapper, "sdpa"):
        sequence = wrapper.model.generate(
            **inputs, **kwargs, max_new_tokens=max_tokens, return_dict_in_generate=False,
            output_attentions=False, output_hidden_states=False,
        )
    ids = sequence[0, inputs["input_ids"].shape[1]:].tolist()
    return _replay(wrapper, inputs, ids, question)
