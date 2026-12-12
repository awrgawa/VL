"""Score response-token states with InsLen, GLSIM, SVAR, and their components.

The caption and POPE runners and the false-premise experiments use this
module. Small sweeps can collect states directly with ``generate_image``.
``replay_generation.py`` supplies the same ``Generation`` format when the
response token IDs are already known.

Call ``score_candidates`` with a model wrapper, a ``Generation``, aligned
response indices and vocabulary IDs, and named detector configurations. It
returns one score per mention per configuration, aligned to the input order.
The caller handles labels, data splits, and AUROC. Layer indices refer to
the stored hidden-state tuple, while SVAR uses zero-based attention layers.
Projection and geometry caches let candidate configurations share a replay.
"""

from dataclasses import dataclass
from functools import cache

import torch
import torch.nn.functional as F


def _attention_mass(layers, image_start, image_end):
    # Select the predicting token's query before stacking, especially in prefill.
    rows = torch.stack([attn[0, :, -1, image_start:image_end + 1] for attn in layers])
    return rows.sum(dim=(1, 2), dtype=torch.float32)


@dataclass
class Generation:
    """A prompt, its response IDs, and the states used to score response tokens.

    Image bounds are inclusive indices in the unpadded prompt. Predictor
    rows precede the response token they score. For token zero, that row is
    the final prompt position. Emitted rows advance one step and can use the
    stored or replayed final response state.
    """

    answer: str
    ids: list
    image_start: int
    image_end: int
    prompt: tuple
    predictive_hidden: torch.Tensor
    predictive_attention: torch.Tensor
    replay_last: object
    final_state: tuple | None = None
    instruction_text: slice | None = None
    prompt_ids: list[int] | None = None
    image_lens_cache: dict | None = None

    def state(self, index, state_source="predictor"):
        """Return hidden states and image-attention mass for a response index."""
        if not 0 <= index < len(self.ids):
            raise IndexError(f"Response index out of range: {index}")
        if state_source not in ("predictor", "emitted"):
            raise ValueError(f"Unknown state source: {state_source}")
        step = index + (state_source == "emitted")
        if step < len(self.ids):
            return self.predictive_hidden[step], self.predictive_attention[step]
        if self.final_state is None:
            self.final_state = self.replay_last()
        return self.final_state


@torch.inference_mode()
def generate_image(wrapper, image, question, *, max_tokens, decoding, temperature=0.1):
    """Decode one prompt and retain predictor states for the small sweep runners."""
    inputs = wrapper._build_inputs(image, question)
    input_ids = inputs["input_ids"]
    image_start, image_end = wrapper._image_token_span(input_ids[0])
    generate_kwargs = {"do_sample": decoding == "sample", "num_beams": 1}
    if decoding == "sample":
        generate_kwargs["temperature"] = temperature
    output = wrapper.model.generate(
        **inputs, **generate_kwargs, max_new_tokens=max_tokens,
        return_dict_in_generate=True, output_hidden_states=True, output_attentions=True,
    )
    sequences = output.sequences
    ids = sequences[0, input_ids.shape[1]:].tolist()
    if len(output.hidden_states) != len(ids) or len(output.attentions) != len(ids):
        raise RuntimeError("Generation states and response tokens have different lengths")
    prompt = tuple(layer[0] for layer in output.hidden_states[0])
    hidden = torch.stack([
        torch.stack([layer[0, -1] for layer in step]) for step in output.hidden_states
    ])
    attention = torch.stack([
        _attention_mass(step, image_start, image_end) for step in output.attentions
    ])
    answer = wrapper.processor.tokenizer.decode(
        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False,
    )

    @torch.inference_mode()
    def replay_last():
        replay_inputs = dict(inputs)
        replay_inputs["input_ids"] = sequences
        replay_inputs.pop("position_ids", None)
        for key in ("attention_mask", "token_type_ids", "mm_token_type_ids"):
            if key in replay_inputs:
                old = replay_inputs[key]
                fill = 1 if key == "attention_mask" else 0
                replay_inputs[key] = F.pad(old, (0, len(ids)), value=fill)
        replay = wrapper.model(
            **replay_inputs, use_cache=False, output_hidden_states=True,
            output_attentions=True, return_dict=True,
        )
        return (
            torch.stack([layer[0, -1] for layer in replay.hidden_states]),
            _attention_mass(replay.attentions, image_start, image_end),
        )

    return Generation(answer, ids, image_start, image_end, prompt, hidden, attention, replay_last)


def _final_norm(wrapper):
    """Find the language model's final normalization, outside its vision tower."""
    pending = [wrapper.model]
    seen = set()
    for module in pending:
        if id(module) in seen:
            continue
        seen.add(id(module))
        for attr in ("language_model", "model", "text_model", "decoder"):
            child = getattr(module, attr, None)
            if child is not None:
                pending.append(child)
        for attr in ("norm", "final_layernorm", "final_layer_norm"):
            norm = getattr(module, attr, None)
            if norm is not None:
                return norm
    raise ValueError("Could not locate final language-model normalization")


@torch.inference_mode()
def score_candidates(wrapper, generated, mentions, candidates):
    """Score aligned mentions from one captured or replayed response.

    InsLen candidates can request a diagnostic component instead of the
    combined score. ``Local`` uses the same image patches and response state
    as that candidate's CLS, before applying instruction confidence.
    """
    if not mentions:
        return {name: [] for name in candidates}
    head = wrapper.model.get_output_embeddings()
    if head is None:
        raise ValueError("The checkpoint does not expose its language-model output embeddings")
    device = generated.predictive_hidden.device
    token_ids = torch.tensor([token for _, token in mentions], device=device)
    image_span = slice(generated.image_start, generated.image_end + 1)
    instruction_span = slice(generated.image_end + 1, None)
    num_hidden = len(generated.prompt)
    scales = {
        "image": {config.get("image_scale", config["scale"]) for config in candidates.values()
                  if config["detector"] != "SVAR"},
        "instruction": {config.get("instruction_scale", config["scale"])
                        for config in candidates.values() if config["detector"] == "InsLen"},
    }

    @cache
    def final_norm():
        return _final_norm(wrapper)

    def normalize(states, layer, norm):
        if norm and layer != num_hidden - 1:
            states = final_norm()(states)
        return states

    @cache
    def prompt_states(layer, norm):
        layer = layer % num_hidden if -num_hidden <= layer < 0 else layer
        return normalize(generated.prompt[layer], layer, norm)

    @cache
    def selected_states(source):
        pairs = [generated.state(index, source) for index, _ in mentions]
        return tuple(map(torch.stack, zip(*pairs)))

    @cache
    def response_states(layer, norm, source):
        layer = layer % num_hidden if -num_hidden <= layer < 0 else layer
        return normalize(selected_states(source)[0][:, layer], layer, norm).float()

    @cache
    def lens(layer, norm, region):
        image_cache = generated.image_lens_cache if region == "image" else None
        if image_cache is not None:
            image_key = (layer, norm, tuple(token for _, token in mentions), tuple(sorted(scales["image"])))
            if image_key in image_cache:
                return image_cache[image_key]
        span = {"image": image_span, "instruction": instruction_span,
                "instruction_text": generated.instruction_text}[region]
        if span is None:
            raise ValueError("This generation has no aligned instruction-text span")
        states = prompt_states(layer, norm)[span]
        # Project once per layer/normalization/scale. Retain only the mentioned
        # vocabulary columns after the full normalization over the vocabulary.
        columns = {scale: [] for scale in scales["image" if region == "image" else "instruction"]}
        for block in states.split(128):
            logits = head(block.to(dtype=head.weight.dtype)).float()
            for scale, entries in columns.items():
                scaled = logits if scale == 1 else logits * scale
                entries.append(scaled.softmax(dim=-1).index_select(-1, token_ids))
        result = {scale: torch.cat(entries).T for scale, entries in columns.items()}
        if image_cache is not None:
            image_cache[image_key] = result
        return result

    @cache
    def local(image_layer, response_layer, lens_norm, geometry_norm, scale, k, source):
        patches = prompt_states(image_layer, geometry_norm)[image_span]
        probs = lens(image_layer, lens_norm, "image")[scale]
        top = probs.topk(min(k, len(patches)), dim=1).indices
        response = response_states(response_layer, geometry_norm, source)
        visual = F.normalize(patches[top].float(), dim=-1)
        return (visual * F.normalize(response, dim=-1)[:, None]).sum(dim=-1).mean(dim=-1)

    @cache
    def global_cos(response_layer, anchor_layer, norm, source):
        response = response_states(response_layer, norm, source)
        anchor = prompt_states(anchor_layer, norm)[-1].float()
        return F.cosine_similarity(response, anchor[None, :])

    @cache
    def context(layer, response_layer, lens_norm, geometry_norm, scale, m, bias, source, text_only):
        region = "instruction_text" if text_only else "instruction"
        span = generated.instruction_text if text_only else instruction_span
        probs = lens(layer, lens_norm, region)[scale]
        instruction = prompt_states(layer, geometry_norm)[span]
        values, top = probs.topk(min(m, len(instruction)), dim=1)
        response = response_states(response_layer, geometry_norm, source)
        contexts = instruction[top].float().mean(dim=1)
        diff = (response - contexts).norm(dim=-1) / response.norm(dim=-1).clamp_min(1e-12)
        confidence = values.mean(dim=1)
        return values[:, 0], confidence, (bias - diff) * confidence

    @cache
    def cumulative_attention(source):
        return F.pad(selected_states(source)[1].cumsum(dim=-1), (1, 0))

    output = {}
    for name, config in candidates.items():
        detector = config["detector"]
        source = config.get("state_source", "predictor")
        if detector == "SVAR":
            layers = config["layers"]
            if layers == list(range(layers[0], layers[-1] + 1)):
                sums = cumulative_attention(source)
                output[name] = sums[:, layers[-1] + 1] - sums[:, layers[0]]
            else:
                output[name] = selected_states(source)[1][:, layers].sum(dim=-1)
            continue
        norm = config.get("norm", False)
        lens_norm = config.get("lens_norm", norm)
        geometry_norm = config.get("geometry_norm", norm)
        image_layer = config["image_layer"]
        response_layer = config["response_layer"]
        image_scale = config.get("image_scale", config["scale"])
        weight = config["weight"]
        visual_score = local(image_layer, response_layer, lens_norm, geometry_norm,
                             image_scale, config["k"], source)
        if detector == "GLSIM":
            anchor_layer = config.get("global_prompt_layer", response_layer)
            global_score = global_cos(config.get("global_response_layer", image_layer),
                                      anchor_layer, geometry_norm, source)
            output[name] = weight * global_score + (1 - weight) * visual_score
        elif detector == "InsLen":
            layer = config["instruction_layer"]
            scale = config.get("instruction_scale", config["scale"])
            cafe, confidence, ccs = context(layer, response_layer, lens_norm, geometry_norm, scale,
                                            config["context_num"], config["bias"], source,
                                            config.get("instruction_text_only", False))
            cls = visual_score * cafe
            component = config.get("diagnostic_component")
            if component is None:
                output[name] = weight * cls + (1 - weight) * ccs
            else:
                output[name] = {"CAFe": cafe, "confidence": confidence, "CLS": cls,
                                "CCS": ccs, "Local": visual_score}[component]
        else:
            raise ValueError(f"Unknown detector: {detector}")
    values = torch.stack(tuple(output.values())).cpu().tolist()
    return dict(zip(output, values))


def detector_candidates(model_key):
    """Return reference settings and nearby candidates for the small sweeps."""
    settings = {
        "llava-1.5-7b-hf": ((24, 32, 22, 4), (32, 31, 31, 4), (32, 31), 32, 32),
        "QwenVL3": ((35, 35, 35, 4), (35, 35, 35, 4), (35, 35), 16, 36),
        "llava-one-version1.5": ((36, 34, -1, 5), (35, 35, 35, 4), (36, 34), 16, 36),
    }
    (image, response, instruction, m), paper, (g_image, g_response), k, depth = settings[model_key]
    configs = {}
    result_signatures = set()

    def add(name, config, **overrides):
        candidate = {**config, **overrides}
        signature = repr(sorted(candidate.items()))
        if signature not in result_signatures:
            configs[name] = candidate
            result_signatures.add(signature)

    ins = dict(detector="InsLen", image_layer=image, response_layer=response,
               instruction_layer=instruction, k=k, context_num=m, scale=0.1, bias=2, weight=0.6)
    p_image, p_response, p_instruction, p_m = paper
    add("InsLen/released_or_local", ins)
    add("InsLen/paper", ins, image_layer=p_image, response_layer=p_response,
        instruction_layer=p_instruction, context_num=p_m, weight=0.4)
    add("InsLen/weight_0.4", ins, weight=0.4)
    add("InsLen/weight_0.75", ins, weight=0.75)
    for role, layers in (
        ("image_layer", (depth - 12, depth - 8, depth - 4, depth - 2, p_image)),
        ("response_layer", (depth - 4, depth - 2, depth - 1, depth, p_response)),
        ("instruction_layer", (depth - 14, depth - 10, depth - 4, depth - 1, p_instruction)),
    ):
        for layer in layers:
            add(f"InsLen/{role}_{layer}", ins, **{role: layer})
    add("InsLen/context_4_or_5", ins, context_num=4 if m == 5 else 5)
    if depth == 36:
        add("InsLen/final_norm", ins, norm=True)

    gl = dict(detector="GLSIM", image_layer=g_image, response_layer=g_response,
              k=k, scale=0.1, weight=0.5)
    add("GLSIM/released_or_local", gl)
    for weight in (0.15, 0.3, 0.7):
        add(f"GLSIM/weight_{weight}", gl, weight=weight)
    for i, r in ((depth, depth - 2), (depth - 1, depth - 1), (depth - 4, depth - 1),
                 (depth - 8, depth - 1), (depth - 4, depth - 4), (g_image, depth - 4)):
        add(f"GLSIM/layers_{i}_{r}", gl, image_layer=i, response_layer=r)
    if depth == 36:
        add("GLSIM/final_norm", gl, norm=True)
    add("GLSIM/global_response_layer", gl, global_response_layer=g_response)
    add("GLSIM/unscaled_lens", gl, scale=1.0)
    # The GLSIM paper places the prompt anchor at the image layer and the object
    # response at the text layer. The InsLen release uses the opposite order.
    global_pairs = ((g_image, g_response), (depth, depth - 2),
                    (depth - 1, depth - 2), (depth - 4, depth - 1))
    for i, r in dict.fromkeys(global_pairs):
        if i != r:
            add(f"GLSIM/paper_global_{i}_{r}", gl, image_layer=i, response_layer=r,
                global_prompt_layer=i, global_response_layer=r)
    original_i, original_r = g_image, g_response
    if original_i == original_r:
        original_i, original_r = depth, depth - 2
    # The original GLSIM uses an unscaled visual lens. Its authors identify
    # the emitted token state as the representation in the method's equation.
    add("GLSIM/original_equations", gl, image_layer=original_i, response_layer=original_r,
        global_prompt_layer=original_i, global_response_layer=original_r,
        scale=1.0, weight=0.6, state_source="emitted")

    for first, stop in ((4, 18), (0, 8), (2, 14), (8, 22), (12, 26), (18, 32)):
        add(f"SVAR/blocks_{first + 1}_{stop}", {"detector": "SVAR", "layers": list(range(first, stop))})
    return configs
