"""Shared S1 and S2 scoring rules from Section 8 of the Sitamo report.

The caller replays each scoring instruction once for its image and supplies
the actual first aligned token IDs from the original answers. S1 passes a
separate scoring prompt. S2 uses the original prompt and a position count
that ends at the predictor of the first occurrence of the object name.
Top-m contexts are saved as compact means so the caller can discard the
prompt replay immediately and reuse the factors across multiple answers.

All three scores retain the original local similarity. Conf also retains the
original context similarity, whereas Full compares the original response
state to the new scoring context. Only Full needs a new context distance.
"""

from contextlib import contextmanager
from functools import wraps
from math import sqrt
import sys

import torch


@torch.inference_mode()
def factors(wrapper, generated, config, ids, stop=None):
    """Return maximum probability, top-m mean and mean state per target ID.

    Positions run from just after the image through the serialized assistant
    template, excluding the answer. Project the full instruction before
    selecting the prefix, preserving the original logit-lens matrix shape.
    The prefix limit is applied before top-k selection. A short prefix uses
    every available position once, without padding or zero probabilities.
    """
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected a nonempty list of distinct target token IDs")
    if config.get("instruction_text_only", False):
        raise ValueError("S1/S2 positions refer to the entire post-image instruction")
    layer = config["instruction_layer"]
    states = generated.prompt[layer][generated.image_end + 1:]
    if not len(states) or (stop is not None and not 0 < stop <= len(states)):
        raise ValueError(f"Invalid prefix length {stop} for {len(states)} positions")
    norm = config.get("norm", False)
    lens_norm = config.get("lens_norm", norm)
    geometry_norm = config.get("geometry_norm", norm)
    normalized = states
    if (lens_norm or geometry_norm) and layer % len(generated.prompt) != len(generated.prompt)-1:
        from sweep_common import _final_norm
        normalized = _final_norm(wrapper)(states)
    head = wrapper.model.get_output_embeddings()
    scale = config.get("instruction_scale", config["scale"])
    lens = normalized if lens_norm else states
    logits = head(lens.to(dtype=head.weight.dtype)).float()
    logits.mul_(scale)
    indices = torch.as_tensor(ids, device=states.device, dtype=torch.long)
    probs = logits.softmax(-1).index_select(-1, indices).T[:, :stop]
    values, top = probs.topk(min(config["context_num"], probs.shape[1]), dim=1)
    geometry = normalized if geometry_norm else states
    means = geometry[top].float().mean(dim=1)
    confidence = torch.stack((values[:, 0], values.mean(dim=1)), dim=1).tolist()
    return {token: (a, p, z) for token, (a, p), z in zip(ids, confidence, means, strict=True)}


@torch.inference_mode()
def response_state(generated, config, index):
    """Gather only the aligned answer representation for the frozen detector."""
    hidden, _ = generated.state(index, config.get("state_source", "predictor"))
    layer = config["response_layer"]
    if config.get("geometry_norm", config.get("norm", False)) and layer % len(hidden) != len(hidden)-1:
        raise ValueError("The frozen response geometry uses unmodified intermediate layers")
    # Copy even when the source already has float32 precision, so retaining
    # one vector never keeps the complete response replay alive.
    return hidden[layer].to(dtype=torch.float32, copy=True)


def _similarities(response, contexts, bias):
    """Compute the context similarity along the last dimension in float32."""
    return bias - (response - contexts).norm(dim=-1) / response.norm().clamp_min(1e-12)


@torch.inference_mode()
def similarity(response, z):
    """Return Scon with the common offset of 2 used by all three models."""
    return float(_similarities(response, z, 2.0))


@torch.inference_mode()
def combine(config, response, local, h, context, token):
    """Apply Eq. 4 to all scoring contexts with one device synchronization."""
    w = config["weight"]
    entries = [bank[token] for bank in context.values()]
    z = torch.stack([entry[2] for entry in entries])
    distances = _similarities(response, z, config["bias"]).tolist()
    scores = {}
    for name, (a, p, _), hs in zip(context, entries, distances, strict=True):
        cls = local * a
        scores[name + "_CLS"] = cls
        scores[name + "_Conf"] = w * cls + (1 - w) * h * p
        scores[name + "_Full"] = w * cls + (1 - w) * hs * p
    return scores


def _grouped_forward(attn):
    """Group independent attention heads without reducing vision resolution.

    Only the large, single-image eager path is replaced. Each group sees all
    keys and queries. Both towers apply rotary embeddings before attention.
    OneVision includes one extra class token and its single-image attention
    mask is an all-zero additive mask. Qwen uses its native eager kernel.
    """
    original = attn.forward
    module = sys.modules[type(attn).__module__]
    rice = type(attn).__name__ == "RiceAttention"

    @wraps(original)
    def forward(hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None, **kwargs):
        length = len(hidden_states)
        if (length - int(rice) <= 2048 or len(cu_seqlens) != 2 or attn.training
                or position_embeddings is None
                or (not rice and attn.config._attn_implementation != "eager")):
            return original(hidden_states, cu_seqlens, rotary_pos_emb, position_embeddings, **kwargs)

        qkv = attn.qkv(hidden_states).view(length, 3, attn.num_heads, -1)
        q, k, v = qkv.unbind(1)
        q, k = module.apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        groups = []
        for start in range(0, attn.num_heads, 2):
            qg, kg, vg = (x[:, start:start+2].transpose(0, 1) for x in (q, k, v))
            if rice:
                weights = (qg @ kg.transpose(1, 2)) / sqrt(attn.head_dim)
                weights = weights.softmax(-1, dtype=torch.float32).to(qg.dtype)
                groups.append((weights @ vg).transpose(0, 1))
                del weights
            else:
                result = module.eager_attention_forward(
                    attn, qg[None], kg[None], vg[None], attention_mask=None,
                    scaling=attn.scaling, dropout=0.0, is_causal=False,
                )[0]
                groups.append(result[0])
        return attn.proj(torch.cat(groups, dim=1).reshape(length, -1))

    return forward


@contextmanager
def low_memory_vision(wrapper):
    """Limit transient attention tensors on large images for a lean retry.

    Changes are scoped to vision blocks on this inference worker's model.
    LLaVA-1.5, the text decoder and attention backends other than the reviewed
    eager implementations are left unchanged.
    """
    visual = getattr(wrapper.model.model, "visual", None)
    saved = []
    try:
        for block in getattr(visual, "blocks", ()):
            attn = block.attn
            if type(attn).__name__ in ("RiceAttention", "Qwen3VLVisionAttention"):
                saved.append((attn, vars(attn).get("forward")))
                attn.forward = _grouped_forward(attn)
        yield
    finally:
        for attn, original in saved:
            if original is None:
                del attn.forward
            else:
                attn.forward = original
