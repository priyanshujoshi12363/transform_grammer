import re
from difflib import SequenceMatcher
from itertools import permutations

from .inflect import VERB_FORMS, convert_verb, pluralize, singularize

START = "$START"
KEEP = "$KEEP"
DELETE = "$DELETE"
MERGE = "$MERGE"
APPEND = "$APPEND_"
REPLACE = "$REPLACE_"

CASE_LOWER = "$CASE_LOWER"
CASE_UPPER = "$CASE_UPPER"
CASE_CAPITAL = "$CASE_CAPITAL"
NOUN_PLURAL = "$NOUN_PLURAL"
NOUN_SINGULAR = "$NOUN_SINGULAR"

BASIC_TAGS = (KEEP, DELETE, MERGE)
TRANSFORM_TAGS = (
    CASE_LOWER, CASE_UPPER, CASE_CAPITAL, NOUN_PLURAL, NOUN_SINGULAR,
    *(f"$VERB_{a}_{b}" for a, b in permutations(VERB_FORMS, 2)),
)

_LETTER = r"[^\W\d_]"
_TOKEN_RE = re.compile(
    rf"\d+(?:[.,]\d+)*|{_LETTER}+(?:'{_LETTER}+)*|[^\s\w]|_")
_NO_SPACE_BEFORE = set(".,!?;:%)]}'\"")
_NO_SPACE_AFTER = set("([{$#")
_TIGHT = set("-/@_")


def tokenize(text):
    return _TOKEN_RE.findall(text)


def _alnum(token):
    return bool(token) and (token[-1].isalnum() or token[0].isalnum())


def detokenize(tokens):
    if not tokens:
        return ""
    out = [tokens[0]]
    suppress = False
    for i, tok in enumerate(tokens[1:], start=1):
        prev = tokens[i - 1]
        tight = tok in _TIGHT and _alnum(prev) and i + 1 < len(tokens) \
            and _alnum(tokens[i + 1])
        if suppress or tight or (tok and tok[0] in _NO_SPACE_BEFORE) \
                or (prev and prev[-1] in _NO_SPACE_AFTER):
            out.append(tok)
        else:
            out.append(" " + tok)
        suppress = tight
    return "".join(out)


def apply_transform(word, tag):
    if tag == CASE_LOWER:
        out = word.lower()
    elif tag == CASE_UPPER:
        out = word.upper()
    elif tag == CASE_CAPITAL:
        out = word[:1].upper() + word[1:]
    elif tag == NOUN_PLURAL:
        out = pluralize(word)
    elif tag == NOUN_SINGULAR:
        out = singularize(word)
    elif tag.startswith("$VERB_"):
        src, tgt = tag[6:].split("_")
        out = convert_verb(word.lower(), src, tgt)
        if out is not None and word[:1].isupper():
            out = out[:1].upper() + out[1:]
    else:
        return None
    return out if out and out != word else None


def infer_transform(source, target):
    for tag in TRANSFORM_TAGS:
        if apply_transform(source, tag) == target:
            return tag
    return None


def apply_tags(tokens, tags):
    if len(tags) != len(tokens) + 1:
        raise ValueError(f"need {len(tokens) + 1} tags, got {len(tags)}")

    produced = []
    merge_flags = []

    def emit(pieces, merge=False):
        for piece in pieces:
            produced.append(piece)
            merge_flags.append(False)
        if merge and merge_flags:
            merge_flags[-1] = True

    for index, (token, tag) in enumerate(zip([START] + tokens, tags)):
        is_start = index == 0
        base = [] if is_start else [token]
        if tag == KEEP:
            emit(base)
        elif tag == DELETE:
            emit([])
        elif tag == MERGE:
            emit(base, merge=True)
        elif tag.startswith(APPEND):
            emit(base + [tag[len(APPEND):]])
        elif tag.startswith(REPLACE):
            emit([tag[len(REPLACE):]])
        else:
            changed = None if is_start else apply_transform(token, tag)
            emit([changed] if changed else base)

    out = []
    pending = False
    for token, merge in zip(produced, merge_flags):
        if pending and out:
            out[-1] += token
        else:
            out.append(token)
        pending = merge
    return out


def tags_for(source, target):
    src = [START] + source
    tgt = [START] + target
    tags = [KEEP] * len(src)
    fixed = [False] * len(src)

    for op, i1, i2, j1, j2 in SequenceMatcher(a=src, b=tgt, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op == "insert":
            anchor = i1 - 1
            if anchor >= 0 and not fixed[anchor]:
                tags[anchor] = APPEND + tgt[j1]
                fixed[anchor] = True
            continue
        n_src, n_tgt = i2 - i1, j2 - j1
        if op == "delete":
            for k in range(i1, i2):
                tags[k] = DELETE
                fixed[k] = True
            continue
        if n_src == 2 and n_tgt == 1 and src[i1] + src[i1 + 1] == tgt[j1]:
            tags[i1] = MERGE
            fixed[i1] = fixed[i1 + 1] = True
            continue
        paired = min(n_src, n_tgt)
        for k in range(paired):
            s, t = src[i1 + k], tgt[j1 + k]
            if s == t:
                continue
            tags[i1 + k] = infer_transform(s, t) or (REPLACE + t)
            fixed[i1 + k] = True
        if n_src > n_tgt:
            for k in range(i1 + paired, i2):
                tags[k] = DELETE
                fixed[k] = True
        elif n_tgt > n_src:
            anchor = i1 + paired - 1
            if anchor >= 0 and not fixed[anchor]:
                tags[anchor] = APPEND + tgt[j1 + paired]
                fixed[anchor] = True
    return tags


def align(source, target, max_iters=4):
    steps = []
    current = list(source)
    for _ in range(max_iters):
        if current == target:
            break
        tags = tags_for(current, target)
        if all(t == KEEP for t in tags):
            break
        nxt = apply_tags(current, tags)
        if nxt == current:
            break
        steps.append(tags)
        current = nxt
    return steps, current == target
