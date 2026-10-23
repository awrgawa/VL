import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from util.alignment import word_first_token_positions

# Models whose duplicate-word key is the evaluator's (singularised, phrase-merged)
# word instead of the raw caption token.
SPECIAL_TOKENIZER_MODELS = (
    "internVL",
    "mPLUG_Owl3",
    "Qwen3-VL-8B-Instruct",
    "llava-one-version1.5",
    "Pixtral",
)


def compute_svar(attn, image_start, image_end, layer_list):
    """Sum attention mass over the image region across the given layers.

    ``image_end`` is the index of the last image token (inclusive), as everywhere
    else in this module.
    """
    if attn == []:
        return 0
    attn = attn[:, :, :, image_start:image_end + 1].sum(dim=-1)
    attn = attn[:, :, 0].sum(dim=-1)
    return sum(attn[layer] for layer in layer_list)


def _get_tokenizer(model):
    return getattr(model, "tokenizer", None) or model.processor.tokenizer


def _word_key(args, cap_dict, target_indexes, idx, true_idx, tokens):
    """Key used to score each distinct word once (its first mention)."""
    if args.lvlm in SPECIAL_TOKENIZER_MODELS:
        return cap_dict[_WORD_KEY_DICT[target_indexes]][idx][0]
    return tokens[true_idx]


_WORD_KEY_DICT = {
    "recall_idxs": "recall_words",
    "hallucination_idxs": "mscoco_hallucinated_words",
}
_COLLECTED_INDEXES = ("recall_idxs", "hallucination_idxs")


@dataclass
class WordState:
    """Precomputed per-word tensors shared by all detectors for one word.

    Built once per target word by :func:`_build_word_state`; each
    :func:`score_*` detector then reads the slices it needs. This avoids
    recomputing the shared Global / Top-k / Context quantities for every
    detector while keeping each detector self-contained.
    """

    token: int
    w: torch.Tensor                       # max question prob for this token
    detected_embeddings: torch.Tensor     # answer_hidden_states[toke_idx - 1]
    detected_embeddings_norm: torch.Tensor
    global_cos_matrix: torch.Tensor       # Global detector raw score (GLSIM family)
    top_k_cos_matrix: torch.Tensor        # Top-k / Local detector raw score (GLSIM family)
    ils_top_k_cos_matrix: torch.Tensor    # Top-k / Local detector raw score (ILS family, decoupled)
    mean_context_prob: torch.Tensor       # context-family shared probability
    weighed_diff: torch.Tensor            # context-family shared difference
    svar: torch.Tensor                    # SVAR detector raw score


# ---------------------------------------------------------------------------
# Individual detectors. Each consumes a WordState (and the scalar `bias` where
# needed) and returns the score tensor for one word; the dispatcher appends it
# to the matching "*_true" / "*_false" matrix.
# ---------------------------------------------------------------------------

def score_global(state):
    """Global alignment between the final instruction embedding and the word."""
    return state.global_cos_matrix.reshape([1, 1])


def score_top_k(state):
    """Local (Top-k) cosine similarity between the word and image patches."""
    return state.top_k_cos_matrix


def calibrated_local_score(state):
    """Calibrated Local score: ILS-family Top-k similarity weighted by word prob."""
    return state.w.reshape([1, 1]).to(state.ils_top_k_cos_matrix.device) * state.ils_top_k_cos_matrix


def context_consistency_score(state, bias):
    """Context-consistency score from the context-weighed difference and word prob."""
    return (bias - state.weighed_diff.mean().cpu()) * state.mean_context_prob


def score_mean_prob(state):
    """Mean probability of the word over its top-k context tokens."""
    return state.mean_context_prob


def score_svar(state):
    """SVAR score from the answer attention mass over the image region."""
    return state.svar.reshape([1, 1]).cpu()


# ---------------------------------------------------------------------------
# lm_head helpers (kept tiny to avoid recomputing logits per detector).
# ---------------------------------------------------------------------------

def _lm_head_probs(model, hidden, temperature):
    """Run lm_head on ``hidden`` and return softmax-over-vocab probabilities."""
    with torch.inference_mode():
        logits = model.model.lm_head(hidden).detach().cpu().float()
    return (temperature * logits).softmax(dim=-1)


def _lm_head_raw(model, hidden, temperature, image_start, image_end):
    """lm_head probabilities restricted to the image region, shaped for top-k."""
    with torch.inference_mode():
        logits = model.model.lm_head(hidden).detach().cpu().float()
    probs = (temperature * logits).softmax(dim=-1)           # [1, seq, vocab]
    probs = probs.unsqueeze(0)[:, :, image_start:image_end + 1]  # [1, 1, img_len, vocab]
    probs = probs.numpy().transpose(3, 0, 2, 1).max(axis=3)   # [vocab, 1, img_len]
    return probs


def _top_k_cos(token, detected_norm, image_embeddings, softmax_probs_raw, k, num_layers):
    """Top-k (Local) cosine similarity between a word and the image patches."""
    token_prob = softmax_probs_raw[token]
    top_k_indices = np.argsort(token_prob, axis=1)[:, -k:]
    top_k_embeddings = F.normalize(
        image_embeddings[torch.arange(num_layers).unsqueeze(1), top_k_indices, :],
        p=2, dim=-1,
    )
    cos_sim_k = torch.einsum(
        "id,jkd->ijk", detected_norm.unsqueeze(0), top_k_embeddings
    )
    return cos_sim_k.mean(dim=-1)


# ---------------------------------------------------------------------------
# Per-word shared computation.
# ---------------------------------------------------------------------------

def _build_word_state(
    *,
    token,
    toke_idx,                         # index of `token` in the generated answer (exact mention)
    softmax_probs_question,           # ILS instruction probs (w + context prob)
    glsim_softmax_probs_raw,
    ils_softmax_probs_raw,
    answer_hidden_states,
    prompt_last_hidden,               # [layer + 1, dim]: last prompt position (step that generates answer token 0)
    first_token_attention,            # [layer, head, 1, seq]: same step's attention
    glsim_image_embeddings,
    ils_image_embeddings,
    glsim_question_final_embeddings,
    ils_question_embeddings,
    glsim_image_layer,
    glsim_text_layer,
    ils_image_layer,
    ils_text_layer,
    answer_attention,
    image_start,
    image_end,
    layer_list,
    k,
    context_num,
):
    """Compute all shared per-word tensors and bundle them into a WordState.

    The GLSIM-family detectors (``global_cos_matrix``, ``top_k_cos_matrix``)
    use the ``glsim_*`` layers, while the ILS-family detectors
    (``calibrated_local``, ``context_consistency`` and the ILS combination)
    use the decoupled ``ils_*`` layers, so the two hyperparameter groups
    can be tuned independently.
    """
    w, _ = softmax_probs_question[:, token].max(dim=-1)

    # Answer token j is generated by decoding step j: answer_hidden_states[j - 1] /
    # answer_attention[j - 1] hold that step. Token 0 is generated by the prefill
    # step, i.e. the last prompt position (index -1 would wrap to the last step).
    if toke_idx == 0:
        detected_embeddings = prompt_last_hidden
    else:
        detected_embeddings = answer_hidden_states[toke_idx - 1, :]
    detected_embeddings_norm = F.normalize(detected_embeddings, p=2, dim=-1)

    num_layers = glsim_image_embeddings.shape[0]

    # ---- GLSIM global ----
    global_emb_norm = F.normalize(glsim_question_final_embeddings, p=2, dim=-1)
    global_cos = torch.matmul(
        global_emb_norm, detected_embeddings_norm[glsim_image_layer].unsqueeze(0).T
    )
    global_cos, _ = global_cos.max(dim=0)

    # ---- GLSIM top_k (Local) ----
    glsim_top_k = _top_k_cos(
        token, detected_embeddings_norm[glsim_text_layer],
        glsim_image_embeddings, glsim_softmax_probs_raw, k, num_layers,
    )

    # ---- ILS top_k (Local), decoupled layers ----
    ils_top_k = _top_k_cos(
        token, detected_embeddings_norm[ils_text_layer],
        ils_image_embeddings, ils_softmax_probs_raw, k, num_layers,
    )

    # ---- Context block (ILS family: ils instruction + ils text) ----
    context_probs, context_index = torch.topk(
        softmax_probs_question[:, token], dim=0, k=context_num
    )
    context_embeddings = ils_question_embeddings[:, context_index, :].mean(dim=1)

    detected_embedding = detected_embeddings[ils_text_layer]
    diff_embeddings = (detected_embedding - context_embeddings).norm(dim=-1)
    detected_norm = detected_embedding.norm(dim=-1)
    weighed_diff = diff_embeddings / detected_norm

    mean_context_prob = context_probs.mean().reshape([1, 1]).cpu()

    # ---- SVAR (answer attention) ----
    if answer_attention == []:
        svar = torch.Tensor([0])
    else:
        step_attention = first_token_attention if toke_idx == 0 else answer_attention[toke_idx - 1]
        svar = compute_svar(step_attention, image_start, image_end, layer_list)
        torch.cuda.synchronize()

    return WordState(
        token=token,
        w=w,
        detected_embeddings=detected_embeddings,
        detected_embeddings_norm=detected_embeddings_norm,
        global_cos_matrix=global_cos,
        top_k_cos_matrix=glsim_top_k,
        ils_top_k_cos_matrix=ils_top_k,
        mean_context_prob=mean_context_prob,
        weighed_diff=weighed_diff,
        svar=svar,
    )


# ---------------------------------------------------------------------------
# Top-level dispatcher (called by main in evaluate.py).
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_scores(
    args,
    vq_hidden_states,
    answer_hidden_states,
    output_ids,
    image_start,
    image_end,
    answer_start,
    tokens,
    final_ans,
    img_id,
    model,
    evaluator,
    answer_attention,
    k=32,
    # GLSIM-family layers (global_cos_matrix, top_k_cos_matrix).
    glsim_image_layer=None,
    glsim_text_layer=None,
    # Legacy flat names kept for backward compatibility -> map to GLSIM.
    image_layer=32,  # llava: 32, internvl: 28
    text_layer=31,  # llava: 31, internvl: 27
    instruction_layer=-1,
    # ILS-family layers (calibrated_local, context_consistency, ils).
    # Decoupled from GLSIM; default to the GLSIM layers when omitted.
    ils_image_layer=None,
    ils_text_layer=None,
    ils_instruction_layer=None,
    context_num=4,
    bias=4,  # llava: 1, internvl: 4
    layer_list=None,
    scale=0.1,
    first_token_attention=None,
):
    """Compute GL_sim detection scores for one generated caption.

    Dispatches each detector (Global, Top-k, Calibrated-Local,
    Context-Consistency, Mean-Prob, SVAR) over every recalled and
    hallucinated word, and returns a dict with one list per score type, each
    containing the per-word scores for recalled (``*_true``) and hallucinated
    (``*_false``) objects, plus an ``_alignment_stats`` dict of word counts.

    Each word is scored at its own first mention: ``util.alignment`` maps the
    word to the answer token that contains its first character, and the hidden
    state / attention of the decoding step that generated that token is used.
    """
    if layer_list is None:
        layer_list = [i for i in range(4, 18)]

    # Resolve GLSIM / ILS layer groups. The ILS family is decoupled from
    # GLSIM: when ils_* are omitted they fall back to the GLSIM layers
    # (backward compatible with the old single-layer config).
    if glsim_image_layer is None:
        glsim_image_layer = image_layer
    if glsim_text_layer is None:
        glsim_text_layer = text_layer
    if ils_image_layer is None:
        ils_image_layer = glsim_image_layer
    if ils_text_layer is None:
        ils_text_layer = glsim_text_layer
    if ils_instruction_layer is None:
        ils_instruction_layer = instruction_layer

    temperature = scale
    # GLSIM-family embeddings / logits.
    glsim_image_embeddings = vq_hidden_states[glsim_image_layer, 0, image_start:image_end + 1].unsqueeze(0)
    glsim_question_final_embeddings = vq_hidden_states[glsim_text_layer, 0, -1, :].unsqueeze(0)
    glsim_softmax_probs_raw = _lm_head_raw(model, vq_hidden_states[glsim_image_layer], temperature, image_start, image_end)

    # ILS-family embeddings / logits (decoupled layers).
    ils_image_embeddings = vq_hidden_states[ils_image_layer, 0, image_start:image_end + 1].unsqueeze(0)
    ils_question_embeddings = vq_hidden_states[ils_instruction_layer, 0, image_end + 1:, :].unsqueeze(0)
    ils_softmax_probs_raw = _lm_head_raw(model, vq_hidden_states[ils_image_layer], temperature, image_start, image_end)
    ils_softmax_probs_question = _lm_head_probs(
        model, vq_hidden_states[ils_instruction_layer, 0, image_end + 1:], temperature
    )

    output_ids_rs = output_ids[answer_start:]
    cap_dict = evaluator.compute_hallucinations(img_id, final_ans, args)

    # One list per score type, split into recalled / hallucinated.
    matrices = {
        "global_cos_matrix_true": [], "global_cos_matrix_false": [],
        "top_k_cos_matrix_true": [], "top_k_cos_matrix_false": [],
        "calibrated_local_true": [], "calibrated_local_false": [],
        "context_consistency_true": [], "context_consistency_false": [],
        "mean_prob_matrix_true": [], "mean_prob_matrix_false": [],
        "svar_true": [], "svar_false": [],
    }

    # Exact position of every caption word's first generated sub-token (see util.alignment).
    word_positions, align_error = word_first_token_positions(_get_tokenizer(model), output_ids_rs, tokens)
    stats = {
        "words_scored": 0,
        "words_unaligned": 0,
        "words_first_token_unavailable": 0,
        "captions_alignment_failed": int(align_error is not None),
    }
    if align_error is not None:
        print(f"warning: caption of image {img_id} could not be aligned to tokens ({align_error}); its words are skipped")
    prompt_last_hidden = vq_hidden_states[:, 0, -1, :]

    with torch.no_grad():
        for target_indexes in _COLLECTED_INDEXES:
            collected_words = []
            for idx, true_idx in enumerate(cap_dict[target_indexes]):
                toke_idx = word_positions[true_idx] if true_idx < len(word_positions) else None
                if toke_idx is None:
                    stats["words_unaligned"] += 1
                    continue
                if toke_idx == 0 and first_token_attention is None:
                    stats["words_first_token_unavailable"] += 1
                    continue
                token = int(output_ids_rs[toke_idx])
                detected_word = _word_key(args, cap_dict, target_indexes, idx, true_idx, tokens)

                # Recall words map to the "*_true" matrices, hallucinated to "*_false".
                suffix = "true" if target_indexes == "recall_idxs" else "false"

                if detected_word in collected_words:
                    continue
                collected_words.append(detected_word)

                state = _build_word_state(
                    token=token,
                    toke_idx=toke_idx,
                    softmax_probs_question=ils_softmax_probs_question,
                    glsim_softmax_probs_raw=glsim_softmax_probs_raw,
                    ils_softmax_probs_raw=ils_softmax_probs_raw,
                    prompt_last_hidden=prompt_last_hidden,
                    first_token_attention=first_token_attention,
                    answer_hidden_states=answer_hidden_states,
                    glsim_image_embeddings=glsim_image_embeddings,
                    ils_image_embeddings=ils_image_embeddings,
                    glsim_question_final_embeddings=glsim_question_final_embeddings,
                    ils_question_embeddings=ils_question_embeddings,
                    glsim_image_layer=glsim_image_layer,
                    glsim_text_layer=glsim_text_layer,
                    ils_image_layer=ils_image_layer,
                    ils_text_layer=ils_text_layer,
                    answer_attention=answer_attention,
                    image_start=image_start,
                    image_end=image_end,
                    layer_list=layer_list,
                    k=k,
                    context_num=context_num,
                )

                matrices[f"global_cos_matrix_{suffix}"].append(score_global(state))
                matrices[f"top_k_cos_matrix_{suffix}"].append(score_top_k(state))
                matrices[f"calibrated_local_{suffix}"].append(calibrated_local_score(state))
                matrices[f"context_consistency_{suffix}"].append(context_consistency_score(state, bias))
                matrices[f"mean_prob_matrix_{suffix}"].append(score_mean_prob(state))
                matrices[f"svar_{suffix}"].append(score_svar(state))
                stats["words_scored"] += 1

    # Not a score list: bookkeeping that evaluate.py pops before accumulating.
    matrices["_alignment_stats"] = stats
    return matrices
