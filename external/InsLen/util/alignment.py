"""Map caption words (NLTK tokens) to positions in the generated token sequence.

The detector needs, for every object word, the index of the *first generated
sub-token* of that exact mention (InsLen Sec. 5.1: "use only the first token").
Looking the word up by token id (the old approach) hits the wrong place when the
same token occurs earlier, misses capitalised / differently segmented words and
confuses "people"/"person". Character offsets avoid all of that.

Pure Python; the tokenizer only needs a ``decode`` method.
"""


def locate_tokens(tokens, text):
    """Return the ``(start, end)`` span of each NLTK token in ``text``.

    ``tokens`` come from ``nltk.word_tokenize(caption.lower())`` and ``text`` is
    the lower-cased decoded answer. Returns ``None`` if any token cannot be found
    (then nothing can be aligned reliably).
    """
    spans = []
    pos = 0
    for tok in tokens:
        # word_tokenize rewrites double quotes as `` and ''
        candidates = (tok, '"') if tok in ("``", "''") else (tok,)
        for cand in candidates:
            start = text.find(cand, pos)
            if start != -1:
                break
        else:
            return None
        spans.append((start, start + len(cand)))
        pos = start + len(cand)
    return spans


def answer_token_spans(tokenizer, ids):
    """Character span of every generated id inside ``tokenizer.decode(ids)``.

    Returns ``(spans, text)`` or ``(None, reason)`` when incremental decoding is
    not prefix-consistent. Special tokens (e.g. EOS) get an empty span.
    """
    spans = []
    prev = ""
    for j in range(len(ids)):
        cur = tokenizer.decode(ids[: j + 1], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        # a trailing U+FFFD is an unfinished multi-byte character that a later token completes
        stable = prev.rstrip("�")
        if not cur.startswith(stable):
            return None, "non-incremental detokenization"
        spans.append((len(stable), len(cur)))
        prev = cur
    return spans, prev


def word_first_token_positions(tokenizer, answer_ids, tokens):
    """For each NLTK token, the index into ``answer_ids`` of the generated token
    that contains the token's first character, or ``None`` if it cannot be aligned.

    Returns ``(positions, error)``; ``error`` is ``None`` unless the whole caption
    could not be aligned (then every position is ``None``).
    """
    positions = [None] * len(tokens)
    ids = [int(i) for i in answer_ids]
    spans, text = answer_token_spans(tokenizer, ids)
    if spans is None:
        return positions, text
    lowered = text.lower()
    if len(lowered) != len(text):
        return positions, "lower-casing changes the answer length"
    word_spans = locate_tokens(tokens, lowered)
    if word_spans is None:
        return positions, "caption tokens not found in decoded answer"
    for k, (start, _) in enumerate(word_spans):
        for j, (s, e) in enumerate(spans):
            if s <= start < e:
                positions[k] = j
                break
    return positions, None
