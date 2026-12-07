#!/usr/bin/env python3
"""Score POPE GLSIM variants in a single generation run per sample (LLaVA-1.5, Qwen3-VL, OneVision).
Place beside evaluate_pope.py. Does not change the original evaluator.
"""
import json
import os
import random
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score

import evaluate_pope as base
from detector.detector import _lm_head_raw, _top_k_cos

GLOBAL = ('G1', 'G2', 'G3', 'G4', 'G5', 'G6')
LOCAL = ('L1', 'L2', 'L3', 'L4')


def select_object_token(tokenizer, object_name):
    # A space-prefixed SentencePiece string can start with a standalone
    # whitespace token (e.g. 29871 in LLaVA-1.5). Skip it, not the
    # word-initial whitespace marker attached to a lexical token.
    ids = tokenizer.encode(' ' + object_name, add_special_tokens=False)
    special = set(tokenizer.all_special_ids)
    for token_id in ids:
        piece = tokenizer.convert_ids_to_tokens(token_id)
        decoded = tokenizer.decode([token_id], skip_special_tokens=True)
        if token_id not in special and piece is not None and decoded.strip() and piece.strip('▁ĠĊ \t\r\n'):
            return ids, token_id
    raise ValueError(f'No lexical object subtoken for {object_name!r}: {ids}')


def combined_scores(scores, w):
    return {f'{g}+{l}': w * scores[g] + (1 - w) * scores[l]
            for gs, ls in ((GLOBAL[:3], LOCAL[:2]), (GLOBAL[3:], LOCAL[2:]))
            for g in gs for l in ls}


def variants(model, prompt, pred, post, answer_id, object_id, start, end, p):
    """Match existing detector's actual layer assignments, including global swap."""
    vi, rt = p['glsim_image_layer'], p['glsim_text_layer']
    # Original global: prompt[rt], response[vi]. Local: visual[vi], response[rt].
    # Pool same post-image prompt region as existing instruction detector,
    # excluding the final position. Includes chat-template formatting tokens.
    if prompt.ndim != 4 or prompt.shape[1] != 1:
        raise ValueError(f'Expected [layers, 1, sequence, hidden], got {prompt.shape}')
    if not (0 <= start <= end < prompt.shape[2] - 1):
        raise ValueError(f'Invalid image span {start}:{end} for {prompt.shape}')
    if not (0 <= vi < prompt.shape[0] and 0 <= rt < prompt.shape[0]):
        raise ValueError(f'Configured layers {vi}/{rt} not in {prompt.shape[0]} hidden states')
    expected = (prompt.shape[0], prompt.shape[-1])
    if tuple(pred.shape) != expected or tuple(post.shape) != expected:
        raise ValueError(f'Unexpected response shapes {pred.shape}, {post.shape}; expected {expected}')
    context = prompt[rt, 0, end + 1:-1]
    if context.shape[0] == 0:
        raise ValueError('Empty post-image prompt pooling region')
    anchors = [prompt[rt, 0, -1], prompt[rt, 0, -2],
               context.float().mean(dim=0).to(prompt.dtype)]
    probs = _lm_head_raw(model, prompt[vi], p['scale'], start, end)
    visual = prompt[vi, 0, start:end + 1].unsqueeze(0)
    if visual.shape[1] < p['k']:
        raise ValueError('Fewer image tokens than configured K')
    scores = {}
    for j, response in enumerate((pred, post)):
        # Preserve normalization and matmul used by the original detector.
        rn = F.normalize(response, p=2, dim=-1)
        for i, anchor in enumerate(anchors):
            gn = F.normalize(anchor.unsqueeze(0), p=2, dim=-1)
            scores[f'G{1 + 3*j + i}'] = (gn @ rn[vi].unsqueeze(0).T).item()
        for i, token in enumerate((answer_id, object_id)):
            scores[f'L{1 + 2*j + i}'] = _top_k_cos(
                token, rn[rt], visual, probs, p['k'], 1).item()
    if not all(np.isfinite(x) for x in scores.values()):
        raise ValueError(f'Nonfinite similarity scores: {scores}')
    return scores


@torch.no_grad()
def evaluate(model, image, question, args):
    inputs = model._build_inputs(image, f'Q: {question}\nA:')
    start, end = model._image_token_span(inputs['input_ids'][0])
    n_prompt = inputs['input_ids'].shape[1]
    image_positions = (inputs['input_ids'][0] == model.image_token_id).nonzero(as_tuple=True)[0]
    # Preserve the original contiguous-span convention for comparability.
    # Log actual image-token count as well, exposing any intervening tokens.
    generation_kwargs = (
        {"do_sample": False, "num_beams": 1}
        if args.lvlm in (base.QWEN_KEY, base.LLAVA_OV_KEY)
        else {"do_sample": True, "temperature": args.inference_temp}
    )
    output = model.model.generate(
        **inputs, max_new_tokens=args.max_tokens, **generation_kwargs,
        return_dict_in_generate=True,
        output_hidden_states=True, output_attentions=False,
    )
    ids = output.sequences[0, n_prompt:]
    if output.hidden_states is None or len(output.hidden_states) != len(ids):
        raise RuntimeError('Expected one predictive hidden-state step per generated token; check generation API')
    tok = model.processor.tokenizer
    answer = tok.decode(ids, skip_special_tokens=True)
    prediction = base.parse_answer(answer)
    index = base.find_answer_token(tok, ids, answer, prediction)
    result = dict(answer=answer, prediction=prediction, answer_token=None,
                  scores=None, skip_reason=None)
    if index is None:
        result['skip_reason'] = 'no_explicit_matching_yes_no'
        return result
    match = re.fullmatch(r'Is there (?:a|an) (.+?) in the image\?', question.strip(), re.I)
    if match is None:
        result['skip_reason'] = 'unsupported_question_template'
        return result
    object_name = match.group(1)
    object_ids, object_id = select_object_token(tok, object_name)
    token = ids[index].item()
    prompt = torch.stack(output.hidden_states[0])
    if prompt.shape[-2] != n_prompt:
        raise RuntimeError('Prompt hidden length differs from input IDs; check image-token expansion')
    pred = torch.stack([h[0, -1] for h in output.hidden_states[index]])
    fallback = index + 1 >= len(output.hidden_states)
    if not fallback:
        post = torch.stack([h[0, -1] for h in output.hidden_states[index + 1]])
    else:
        # Generation ended without processing the selected token. Run a forward
        # pass over the exact prefix through that token, without sampling again.
        full = dict(inputs)
        full['input_ids'] = output.sequences[:, :n_prompt + index + 1]
        if 'attention_mask' in inputs:
            mask = inputs['attention_mask']
            full['attention_mask'] = torch.cat((mask, mask.new_ones((1, index + 1))), dim=1)
        full.pop('position_ids', None)
        full.pop('cache_position', None)
        # Preserve model-specific vision metadata (e.g. Qwen image_grid_thw).
        # Generated tokens are text; extend optional per-token type arrays.
        for key in ('token_type_ids', 'mm_token_type_ids'):
            if key in full:
                types = full[key]
                if types.ndim != 2 or types.shape != inputs['input_ids'].shape:
                    raise RuntimeError(f'Unexpected {key} shape: {types.shape}')
                full[key] = torch.cat((types, types.new_zeros((1, index + 1))), dim=1)
        # Carry forward all vision metadata from the original processor. Reject
        # unknown sequence-aligned fields rather than silently misaligning them.
        known = {'input_ids', 'attention_mask', 'token_type_ids', 'mm_token_type_ids',
                 'pixel_values', 'image_sizes', 'image_grid_thw', 'pixel_attention_mask'}
        for key, value in full.items():
            if (key not in known and torch.is_tensor(value) and value.ndim >= 2
                    and tuple(value.shape[:2]) == (1, n_prompt)):
                raise RuntimeError(f'Unhandled sequence-aligned processor field: {key}')
        fwd = model.model(**full, output_hidden_states=True, output_attentions=False,
                          return_dict=True, use_cache=False)
        post = torch.stack([h[0, -1] for h in fwd.hidden_states])
    p = base.param_dict[args.lvlm]
    scores = variants(model, prompt, pred, post, token, object_id, start, end, p)
    scores['GLSIM'] = args.w * scores['G1'] + (1 - args.w) * scores['L1']
    result.update(answer_token=dict(index=index, id=token, text=tok.decode([token])),
                  generated_token_count=len(ids), prompt_token_count=n_prompt,
                  visual_token_count=end-start+1, image_placeholder_count=len(image_positions),
                  object_name=object_name, object_token_ids=object_ids,
                  object_scored_id=object_id, object_scored_text=tok.decode([object_id], skip_special_tokens=True),
                  object_scored_piece=tok.convert_ids_to_tokens(object_id),
                  combined_scores=combined_scores(scores, args.w),
                  pool_token_count=prompt.shape[-2]-end-2,
                  post_forward_fallback=fallback, scores=scores)
    return result


def summarize(records, w):
    report = {}
    for mode in ('pooled', 'yes_only'):
        rows = [r for r in records if r['scores'] is not None and
                (mode == 'pooled' or r['prediction'] == 'yes')]
        labels = [int(r['correct']) for r in rows]
        metrics = {}
        names = (*GLOBAL, *LOCAL, 'GLSIM')
        values = {name: [r['scores'][name] for r in rows] for name in names}
        # Use the same response state for local and global (3*2*2 = 12).
        for gs, ls in ((GLOBAL[:3], LOCAL[:2]), (GLOBAL[3:], LOCAL[2:])):
            for g in gs:
                for l in ls:
                    values[f'{g}+{l}'] = [w*r['scores'][g]+(1-w)*r['scores'][l] for r in rows]
        if len(set(labels)) == 2:
            for name, v in values.items():
                metrics[name] = dict(AUROC=float(roc_auc_score(labels, v)),
                                     AUPR=float(average_precision_score(labels, v)))
        report[mode] = dict(scored=len(rows), correct=sum(labels),
                            incorrect=len(rows)-sum(labels), metrics=metrics)
    return report


def main():
    args = base.parse_args()
    if args.lvlm not in ('llava-1.5-7b-hf', base.QWEN_KEY, base.LLAVA_OV_KEY):
        raise ValueError('Supported models: llava-1.5-7b-hf, QwenVL3, llava-one-version1.5')
    if os.environ.get('HF_HUB_OFFLINE') == '1' or os.environ.get('TRANSFORMERS_OFFLINE') == '1':
        if not args.model_path or not Path(args.model_path).expanduser().is_dir():
            raise FileNotFoundError('Offline run requires --model_path pointing to an existing local checkpoint directory')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cats = base.CATEGORIES if args.category == 'all' else (args.category,)
    questions = {c: base.load_questions(args.data_root, c, args.num_data) for c in cats}
    model = base.POPE_MODELS[args.lvlm](args)
    run = args.output_dir / 'glsim_variants' / args.lvlm / f'seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    run.mkdir(parents=True, exist_ok=False)
    print(f'Results: {run}', flush=True)
    report = dict(args={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                  detector_config=base.param_dict[args.lvlm],
                  global_layer_rule='prompt at glsim_text_layer; response at glsim_image_layer',
                  local_layer_rule='image at glsim_image_layer; response at glsim_text_layer',
                  pooling_rule='mean of post-image prompt positions excluding final position; includes formatting',
                  object_rule='first non-whitespace, non-special lexical subtoken of space-prefixed queried object',
                  scoring_version='v3_reviewed_multimodel_lexical_object_token',
                  decoding_rule=('greedy' if args.lvlm in (base.QWEN_KEY, base.LLAVA_OV_KEY) else 'sampling'),
                  global_keys=dict(zip(GLOBAL, ['last_predictive','penultimate_predictive','pooled_predictive',
                                               'last_post','penultimate_post','pooled_post'])),
                  local_keys=dict(zip(LOCAL, ['answer_predictive','object_predictive','answer_post','object_post'])),
                  categories={})
    for c in cats:
        records=[]
        # Original attached runs were executed independently per category.
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        with (run / f'{c}.jsonl').open('w') as f:
            for q in tqdm(questions[c], desc=c):
                r=evaluate(model, str(args.data_root/'images'/q['image']), q['text'], args)
                row={**q, **r, 'category':c, 'correct':r['prediction']==q['label']}
                f.write(json.dumps(row, allow_nan=False)+'\n'); f.flush(); records.append(row)
        report['categories'][c]=summarize(records,args.w)
        report['categories'][c]['coverage'] = {
            'questions': len(records),
            'scored': sum(r['scores'] is not None for r in records),
            'skipped': sum(r['scores'] is None for r in records),
            'post_forward_fallbacks': sum(r.get('post_forward_fallback', False) for r in records),
        }
        if not report['categories'][c]['coverage']['scored']:
            raise RuntimeError(f'No scored records in {c}; inspect {run / (c + ".jsonl")}')
        with (run/'metrics.json').open('w') as f:
            json.dump(report,f,indent=2,allow_nan=False)
        print(json.dumps({c:report['categories'][c]},indent=2),flush=True)
    print(f'Upload JSONL files and metrics.json from {run}', flush=True)

if __name__ == '__main__':
    main()
