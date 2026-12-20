"""Parameterised Stage 0b task families for automated circuit discovery.

All tasks follow PROJECT_BRIEF.md Section 4:
- Equal-length (clean, corrupted) token pairs
- Single-token targets under the active tokenizer (verified per model)
- Length-grouped batches with NO left-padding
- Dropped-example counts logged honestly
"""

from __future__ import annotations

import random
from typing import Callable

import torch
from transformer_lens import HookedTransformer

from src.tasks.base import (
    TaskBatch,
    TaskResult,
    encode_prompt_pair,
    group_into_length_batches,
    single_token_id,
)


def _build_pair_task(
    model: HookedTransformer,
    task_name: str,
    family: str,
    items: list[tuple[str, str, str, str]],
    n_batches: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> TaskResult:
    """Generic builder for single-target logit_diff tasks.

    Each item is (clean_text, corrupt_text, correct_tok_str, incorrect_tok_str).
    Note: target strings should include leading space when required by the tokenizer.
    """
    rng = random.Random(seed)
    pool = list(items)
    rng.shuffle(pool)

    examples: list[dict] = []
    dropped_target = 0
    dropped_len = 0
    total_gen = 0

    need = n_batches * batch_size * 2
    idx = 0
    max_attempts = max(need * 5, len(pool) * 6, 400)
    while len(examples) < need and total_gen < max_attempts:
        clean_text, corrupt_text, c_str, i_str = pool[idx % len(pool)]
        idx += 1
        total_gen += 1

        c_id = single_token_id(model, c_str)
        i_id = single_token_id(model, i_str)
        if c_id is None or i_id is None or c_id == i_id:
            dropped_target += 1
            continue

        pair = encode_prompt_pair(model, clean_text, corrupt_text)
        if pair is None:
            dropped_len += 1
            continue
        ct, xt = pair
        examples.append(
            {
                "clean_tokens": ct,
                "corrupted_tokens": xt,
                "correct_ids": torch.tensor(c_id, dtype=torch.long),
                "incorrect_ids": torch.tensor(i_id, dtype=torch.long),
            }
        )

    batches, leftover = group_into_length_batches(
        examples=examples,
        task_name=task_name,
        family=family,
        metric_type="logit_diff",
        n_batches=n_batches,
        batch_size=batch_size,
        device=device,
    )
    return TaskResult(
        task_name=task_name,
        family=family,
        metric_type="logit_diff",
        batches=batches,
        dropped_invalid_target=dropped_target,
        dropped_length_mismatch=dropped_len,
        dropped_batch_leftover=leftover,
        total_generated=total_gen,
    )


def _sample_single_token_words(
    model: HookedTransformer, words: list[str], prefix: str = " "
) -> list[tuple[str, int]]:
    out = []
    for w in words:
        tid = single_token_id(model, f"{prefix}{w}")
        if tid is not None:
            out.append((w, tid))
    return out


# ---------------------------------------------------------------------------
# Shared vocabularies (kept clean & simple)
# ---------------------------------------------------------------------------

_NAMES_M = [
    "John", "Paul", "Mark", "David", "James", "Robert", "Michael", "William",
    "Daniel", "Thomas", "Peter", "Kevin", "Brian", "Scott", "Frank", "Henry",
]
_NAMES_F = [
    "Mary", "Sarah", "Linda", "Susan", "Karen", "Nancy", "Lisa", "Helen",
    "Laura", "Alice", "Grace", "Emma", "Anna", "Clara", "Julia", "Marie",
]
_ALL_NAMES = _NAMES_M + _NAMES_F
_PLACES = ["store", "park", "bank", "room", "hall", "shop", "club", "bar", "farm", "mall", "cafe", "gym"]
_OBJECTS = ["drink", "book", "gift", "note", "ring", "ball", "coat", "keys", "card", "pen", "bag", "hat"]
_COMMON_WORDS = [
    "cat", "dog", "car", "tree", "book", "door", "lamp", "chair", "table", "cup",
    "pen", "map", "star", "moon", "sun", "lake", "hill", "road", "city", "ship",
    "bird", "fish", "bear", "wolf", "lion", "deer", "rose", "gold", "iron", "wood",
    "rain", "snow", "wind", "fire", "rock", "sand", "salt", "milk", "cake", "wine",
]
_VERBS_PAST = ["gave", "handed", "passed", "sent", "offered", "showed", "brought", "lent"]


# ---------------------------------------------------------------------------
# TRAIN FAMILY: ioi variants
# ---------------------------------------------------------------------------

def build_ioi_thanks(
    model: HookedTransformer, n_batches: int = 10, batch_size: int = 24, seed: int = 42, device: torch.device | None = None,
) -> TaskResult:
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    names = [w for w, _ in _sample_single_token_words(model, _ALL_NAMES)]
    items = []
    for _ in range(n_batches * batch_size * 3):
        a, b, c = rng.sample(names, 3)
        verb = rng.choice(_VERBS_PAST)
        obj = rng.choice(_OBJECTS)
        clean = f"After the meeting, {a} and {b} spoke briefly. Then {a} {verb} a {obj} to"
        corrupt = f"After the meeting, {c} and {b} spoke briefly. Then {a} {verb} a {obj} to"
        items.append((clean, corrupt, f" {b}", f" {a}"))
    return _build_pair_task(model, "ioi_thanks", "ioi", items, n_batches, batch_size, seed, device)


def build_ioi_question(
    model: HookedTransformer, n_batches: int = 10, batch_size: int = 24, seed: int = 42, device: torch.device | None = None,
) -> TaskResult:
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    names = [w for w, _ in _sample_single_token_words(model, _ALL_NAMES)]
    items = []
    for _ in range(n_batches * batch_size * 3):
        a, b, c = rng.sample(names, 3)
        place = rng.choice(_PLACES)
        clean = f"At the {place}, {a} met {b}. Who did {a} meet? {a} met"
        corrupt = f"At the {place}, {a} met {c}. Who did {a} meet? {a} met"
        items.append((clean, corrupt, f" {b}", f" {c}"))
    return _build_pair_task(model, "ioi_question", "ioi", items, n_batches, batch_size, seed, device)


# ---------------------------------------------------------------------------
# TRAIN FAMILY: greater_than variant
# ---------------------------------------------------------------------------

def build_greater_than_range(
    model: HookedTransformer, n_batches: int = 10, batch_size: int = 24, seed: int = 42, device: torch.device | None = None,
) -> TaskResult:
    """Greater-than over generic range phrasing using clean token boundaries."""
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)

    yy_to_tid: dict[int, int] = {}
    dropped_target = 0
    for yy in range(100):
        tid = single_token_id(model, f"{yy:02d}")
        if tid is not None:
            yy_to_tid[yy] = tid
        else:
            dropped_target += 1

    all_yy_sorted = sorted(yy_to_tid.keys())
    subjects = ["report", "survey", "index", "count", "chart", "model", "score", "record", "table", "draft"]
    valid_subj = [s for s in subjects if single_token_id(model, f" {s}") is not None]
    prefixes = [12, 13, 15, 16, 17]

    def _splits_cleanly(cc: int, yy_val: int) -> bool:
        toks = model.to_str_tokens(f" {cc}{yy_val:02d}", prepend_bos=False)
        return len(toks) == 2 and toks[0] == f" {cc}" and toks[1] == f"{yy_val:02d}"

    valid_ccs_by_yy: dict[int, list[int]] = {}
    for yy in all_yy_sorted:
        ccs = [cc for cc in prefixes if _splits_cleanly(cc, yy) and _splits_cleanly(cc, 1)]
        if ccs:
            valid_ccs_by_yy[yy] = ccs

    target_yys = [20, 28, 34, 42, 48, 52, 58, 64, 68, 74]
    target_yys = [yy for yy in target_yys if yy in valid_ccs_by_yy]
    if len(target_yys) < n_batches:
        cands = [yy for yy in range(15, 85) if yy in valid_ccs_by_yy]
        target_yys = cands[:: max(1, len(cands) // n_batches)]

    batches: list[TaskBatch] = []
    dropped_len = 0
    total_gen = 0
    for b_idx in range(n_batches):
        yy = target_yys[b_idx % len(target_yys)]
        ccs = valid_ccs_by_yy[yy]
        correct_list = [yy_to_tid[y] for y in all_yy_sorted if y > yy]
        incorrect_list = [yy_to_tid[y] for y in all_yy_sorted if y <= yy]
        clean_list, corrupt_list = [], []
        ref_len = None
        attempts = 0
        while len(clean_list) < batch_size and attempts < batch_size * 20:
            attempts += 1
            total_gen += 1
            s = rng.choice(valid_subj)
            cc = rng.choice(ccs)
            clean_text = f"The {s} covered the years {cc}{yy:02d} through {cc}"
            corrupt_text = f"The {s} covered the years {cc}01 through {cc}"
            pair = encode_prompt_pair(model, clean_text, corrupt_text)
            if pair is None:
                dropped_len += 1
                continue
            ct, xt = pair
            if ref_len is None:
                ref_len = int(ct.shape[0])
            elif int(ct.shape[0]) != ref_len:
                dropped_len += 1
                continue
            clean_list.append(ct)
            corrupt_list.append(xt)

        if len(clean_list) < batch_size:
            raise RuntimeError(f"greater_than_range batch {b_idx} produced {len(clean_list)}/{batch_size}")

        batches.append(
            TaskBatch(
                task_name="greater_than_range",
                family="greater_than",
                batch_idx=b_idx,
                metric_type="prob_diff",
                clean_tokens=torch.stack(clean_list, dim=0).to(device),
                corrupted_tokens=torch.stack(corrupt_list, dim=0).to(device),
                correct_ids=torch.tensor(correct_list, dtype=torch.long, device=device),
                incorrect_ids=torch.tensor(incorrect_list, dtype=torch.long, device=device),
                seq_len=int(ref_len),
                metadata={"yy": yy},
            )
        )
    return TaskResult("greater_than_range", "greater_than", "prob_diff", batches, dropped_target, dropped_len, 0, total_gen)


# ---------------------------------------------------------------------------
# TRAIN FAMILY: induction variants
# ---------------------------------------------------------------------------

def _build_induction_variant(
    model: HookedTransformer, task_name: str, seq_half: int, gap: int,
    n_batches: int, batch_size: int, seed: int, device: torch.device,
) -> TaskResult:
    """Repeated random token sequence with configurable half-length and separator gap."""
    rng = random.Random(seed)
    words = [w for w, _ in _sample_single_token_words(model, _COMMON_WORDS)]
    examples = []
    dropped_target = 0
    dropped_len = 0
    total_gen = 0
    need = n_batches * batch_size * 2
    while len(examples) < need and total_gen < need * 5:
        total_gen += 1
        seq = rng.sample(words, seq_half)
        sep = rng.sample([w for w in words if w not in seq], gap) if gap > 0 else []
        target_word = seq[-1]
        alt_word = rng.choice([w for w in words if w not in seq])
        prefix = seq[:-1]
        clean_text = " ".join(seq + sep + prefix)
        corrupt_text = " ".join(prefix + [alt_word] + sep + prefix)
        c_id = single_token_id(model, f" {target_word}")
        i_id = single_token_id(model, f" {alt_word}")
        if c_id is None or i_id is None:
            dropped_target += 1
            continue
        pair = encode_prompt_pair(model, clean_text, corrupt_text)
        if pair is None:
            dropped_len += 1
            continue
        examples.append({
            "clean_tokens": pair[0],
            "corrupted_tokens": pair[1],
            "correct_ids": torch.tensor(c_id, dtype=torch.long),
            "incorrect_ids": torch.tensor(i_id, dtype=torch.long),
        })
    batches, leftover = group_into_length_batches(
        examples, task_name, "induction", "logit_diff", n_batches, batch_size, device
    )
    return TaskResult(task_name, "induction", "logit_diff", batches, dropped_target, dropped_len, leftover, total_gen)


def build_induction_short(model, n_batches=10, batch_size=24, seed=42, device=None):
    return _build_induction_variant(model, "induction_short", 5, 0, n_batches, batch_size, seed, device or torch.device(model.cfg.device))


def build_induction_gap(model, n_batches=10, batch_size=24, seed=42, device=None):
    return _build_induction_variant(model, "induction_gap", 5, 3, n_batches, batch_size, seed, device or torch.device(model.cfg.device))


# ---------------------------------------------------------------------------
# TRAIN FAMILY: copying (3 tasks)
# ---------------------------------------------------------------------------

def build_copy_word(model, n_batches=10, batch_size=24, seed=42, device=None):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    words = [w for w, _ in _sample_single_token_words(model, _COMMON_WORDS)]
    items = []
    for _ in range(n_batches * batch_size * 3):
        a, b = rng.sample(words, 2)
        items.append((f"Word: {a}. Repeat the word:", f"Word: {b}. Repeat the word:", f" {a}", f" {b}"))
    return _build_pair_task(model, "copy_word", "copying", items, n_batches, batch_size, seed, device)


def build_copy_list_first(model, n_batches=10, batch_size=24, seed=42, device=None):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    words = [w for w, _ in _sample_single_token_words(model, _COMMON_WORDS)]
    items = []
    for _ in range(n_batches * batch_size * 3):
        a, b, c, d = rng.sample(words, 4)
        items.append((f"List: {a}, {b}, {c}. First item:", f"List: {d}, {b}, {c}. First item:", f" {a}", f" {d}"))
    return _build_pair_task(model, "copy_list_first", "copying", items, n_batches, batch_size, seed, device)


def build_copy_list_last(model, n_batches=10, batch_size=24, seed=42, device=None):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    words = [w for w, _ in _sample_single_token_words(model, _COMMON_WORDS)]
    items = []
    for _ in range(n_batches * batch_size * 3):
        a, b, c, d = rng.sample(words, 4)
        items.append((f"List: {a}, {b}, {c}. Last item:", f"List: {a}, {b}, {d}. Last item:", f" {c}", f" {d}"))
    return _build_pair_task(model, "copy_list_last", "copying", items, n_batches, batch_size, seed, device)


# ---------------------------------------------------------------------------
# TRAIN FAMILY: sv_agreement (3 tasks)
# ---------------------------------------------------------------------------

_SV_PAIRS = [
    ("cat", "cats"), ("dog", "dogs"), ("bird", "birds"), ("book", "books"),
    ("car", "cars"), ("tree", "trees"), ("girl", "girls"), ("boy", "boys"),
    ("man", "men"), ("woman", "women"), ("child", "children"), ("student", "students"),
    ("teacher", "teachers"), ("doctor", "doctors"), ("author", "authors"), ("king", "kings"),
]
_SV_ATTRACTORS = ["in the room", "on the hill", "near the lake", "by the door", "at the park"]


def _build_sv_task(model, task_name, verb_sg, verb_pl, with_attractor, n_batches, batch_size, seed, device):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    items = []
    for _ in range(n_batches * batch_size * 3):
        sg, pl = rng.choice(_SV_PAIRS)
        attr = f" {rng.choice(_SV_ATTRACTORS)}" if with_attractor else ""
        if rng.random() < 0.5:
            items.append((f"The {sg}{attr}", f"The {pl}{attr}", f" {verb_sg}", f" {verb_pl}"))
        else:
            items.append((f"The {pl}{attr}", f"The {sg}{attr}", f" {verb_pl}", f" {verb_sg}"))
    return _build_pair_task(model, task_name, "sv_agreement", items, n_batches, batch_size, seed, device)


def build_sv_is_are(model, n_batches=10, batch_size=24, seed=42, device=None):
    return _build_sv_task(model, "sv_is_are", "is", "are", False, n_batches, batch_size, seed, device or torch.device(model.cfg.device))


def build_sv_was_were(model, n_batches=10, batch_size=24, seed=42, device=None):
    return _build_sv_task(model, "sv_was_were", "was", "were", True, n_batches, batch_size, seed, device or torch.device(model.cfg.device))


def build_sv_has_have(model, n_batches=10, batch_size=24, seed=42, device=None):
    return _build_sv_task(model, "sv_has_have", "has", "have", True, n_batches, batch_size, seed, device or torch.device(model.cfg.device))


# ---------------------------------------------------------------------------
# TRAIN FAMILY: successor (2 tasks)
# ---------------------------------------------------------------------------

_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def build_successor_month(model, n_batches=10, batch_size=24, seed=42, device=None):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    items = []
    # Use a 2-shot prefix so gpt2-small follows the successor relation cleanly
    prefix = "January -> February\nMay -> June\n"
    for _ in range(n_batches * batch_size * 6):
        i = rng.randrange(len(_MONTHS))
        if i in (0, 4):  # keep query disjoint from few-shot examples
            continue
        j = (i + rng.randint(2, len(_MONTHS) - 2)) % len(_MONTHS)
        cur, nxt = _MONTHS[i], _MONTHS[(i + 1) % len(_MONTHS)]
        alt_cur, alt_nxt = _MONTHS[j], _MONTHS[(j + 1) % len(_MONTHS)]
        items.append((f"{prefix}{cur} ->", f"{prefix}{alt_cur} ->", f" {nxt}", f" {alt_nxt}"))
    return _build_pair_task(model, "successor_month", "successor", items, n_batches, batch_size, seed, device)


def build_successor_day(model, n_batches=10, batch_size=24, seed=42, device=None):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    items = []
    prefix = "Monday -> Tuesday\nThursday -> Friday\n"
    for _ in range(n_batches * batch_size * 6):
        i = rng.randrange(len(_DAYS))
        if i in (0, 3):  # keep query disjoint from few-shot examples
            continue
        j = (i + rng.randint(2, len(_DAYS) - 2)) % len(_DAYS)
        cur, nxt = _DAYS[i], _DAYS[(i + 1) % len(_DAYS)]
        alt_cur, alt_nxt = _DAYS[j], _DAYS[(j + 1) % len(_DAYS)]
        items.append((f"{prefix}{cur} ->", f"{prefix}{alt_cur} ->", f" {nxt}", f" {alt_nxt}"))
    return _build_pair_task(model, "successor_day", "successor", items, n_batches, batch_size, seed, device)


# ---------------------------------------------------------------------------
# VAL FAMILY: antonym (3 tasks)
# ---------------------------------------------------------------------------

_ANTONYM_ADJ = [
    ("hot", "cold"), ("big", "small"), ("fast", "slow"), ("old", "young"),
    ("dark", "light"), ("hard", "soft"), ("high", "low"), ("long", "short"),
    ("rich", "poor"), ("weak", "strong"), ("good", "bad"), ("happy", "sad"),
    ("clean", "dirty"), ("early", "late"), ("open", "closed"), ("full", "empty"),
]
_ANTONYM_DIR = [
    ("up", "down"), ("left", "right"), ("in", "out"), ("on", "off"),
    ("north", "south"), ("east", "west"), ("above", "below"), ("front", "back"),
    ("inside", "outside"), ("over", "under"), ("near", "far"), ("here", "there"),
]
_ANTONYM_VERB = [
    ("start", "stop"), ("push", "pull"), ("give", "take"), ("buy", "sell"),
    ("win", "lose"), ("love", "hate"), ("live", "die"), ("rise", "fall"),
    ("build", "destroy"), ("enter", "exit"), ("lead", "follow"), ("ask", "answer"),
]


def _build_antonym_task(model, task_name, pairs, template, n_batches, batch_size, seed, device):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    # Use 3-shot prefix and compare antonym pair (a->b) vs distinct pair (c->d)
    # so the metric isolates antonym retrieval (matching Todd et al. 2024) rather than
    # competing against exact-word copying of `a`.
    e1, e2, e3 = pairs[0], pairs[1], pairs[2]
    query_pairs = pairs[3:]
    prefix = (
        f"The opposite of {e1[0]} is {e1[1]}.\n"
        f"The opposite of {e2[0]} is {e2[1]}.\n"
        f"The opposite of {e3[0]} is {e3[1]}.\n"
    )
    items = []
    for _ in range(n_batches * batch_size * 5):
        (a, b), (c, d) = rng.sample(query_pairs, 2)
        if rng.random() < 0.5:
            a, b = b, a
        if rng.random() < 0.5:
            c, d = d, c
        items.append((prefix + template.format(w=a), prefix + template.format(w=c), f" {b}", f" {d}"))
    return _build_pair_task(model, task_name, "antonym", items, n_batches, batch_size, seed, device)


def build_antonym_adj(model, n_batches=10, batch_size=24, seed=42, device=None):
    return _build_antonym_task(model, "antonym_adj", _ANTONYM_ADJ, "The opposite of {w} is", n_batches, batch_size, seed, device or torch.device(model.cfg.device))


def build_antonym_dir(model, n_batches=10, batch_size=24, seed=42, device=None):
    return _build_antonym_task(model, "antonym_dir", _ANTONYM_DIR, "The opposite of {w} is", n_batches, batch_size, seed, device or torch.device(model.cfg.device))


def build_antonym_verb(model, n_batches=10, batch_size=24, seed=42, device=None):
    return _build_antonym_task(model, "antonym_verb", _ANTONYM_VERB, "The opposite of {w} is", n_batches, batch_size, seed, device or torch.device(model.cfg.device))


# ---------------------------------------------------------------------------
# VAL FAMILY: bracket_matching (2 tasks)
# ---------------------------------------------------------------------------

def build_bracket_parens(model, n_batches=10, batch_size=24, seed=42, device=None):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    words = [w for w, _ in _sample_single_token_words(model, _COMMON_WORDS)]
    items = []
    for _ in range(n_batches * batch_size * 3):
        w = rng.choice(words)
        items.append((f"open ({w}", f"open [{w}", ")", "]"))
    return _build_pair_task(model, "bracket_parens", "bracket_matching", items, n_batches, batch_size, seed, device)


def build_bracket_quotes(model, n_batches=10, batch_size=24, seed=42, device=None):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    words = [w for w, _ in _sample_single_token_words(model, _COMMON_WORDS)]
    items = []
    for _ in range(n_batches * batch_size * 3):
        w = rng.choice(words)
        items.append((f'quote "{w}', f"quote '{w}", '"', "'"))
    return _build_pair_task(model, "bracket_quotes", "bracket_matching", items, n_batches, batch_size, seed, device)


# ---------------------------------------------------------------------------
# VAL FAMILY: sentiment_flip (2 tasks)
# ---------------------------------------------------------------------------

_POS_WORDS = ["great", "good", "wonderful", "amazing", "fantastic", "lovely", "brilliant", "perfect"]
_NEG_WORDS = ["terrible", "bad", "awful", "horrible", "dreadful", "poor", "boring", "worst"]


def build_sentiment_movie(model, n_batches=10, batch_size=24, seed=42, device=None):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    items = []
    for _ in range(n_batches * batch_size * 4):
        pos, neg = rng.choice(_POS_WORDS), rng.choice(_NEG_WORDS)
        items.append((f"The movie was {pos}. Overall it was", f"The movie was {neg}. Overall it was", " great", " bad"))
    return _build_pair_task(model, "sentiment_movie", "sentiment_flip", items, n_batches, batch_size, seed, device)


def build_sentiment_food(model, n_batches=10, batch_size=24, seed=42, device=None):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    items = []
    for _ in range(n_batches * batch_size * 4):
        pos, neg = rng.choice(_POS_WORDS), rng.choice(_NEG_WORDS)
        items.append((f"The dinner was {pos}. I felt very", f"The dinner was {neg}. I felt very", " happy", " sad"))
    return _build_pair_task(model, "sentiment_food", "sentiment_flip", items, n_batches, batch_size, seed, device)


# ---------------------------------------------------------------------------
# HELD-OUT FAMILY: factual_recall (3 tasks)
# ---------------------------------------------------------------------------

_CAPITALS = [
    ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"),
    ("Japan", "Tokyo"), ("China", "Beijing"), ("England", "London"), ("Russia", "Moscow"),
    ("Canada", "Ottawa"), ("Egypt", "Cairo"), ("Greece", "Athens"), ("Sweden", "Stockholm"),
]
_LANGUAGES = [
    ("France", "French"), ("Germany", "German"), ("Italy", "Italian"), ("Spain", "Spanish"),
    ("Japan", "Japanese"), ("China", "Chinese"), ("Russia", "Russian"), ("Greece", "Greek"),
    ("Sweden", "Swedish"), ("Poland", "Polish"), ("Korea", "Korean"), ("Portugal", "Portuguese"),
]
_CURRENCIES = [
    ("Japan", "yen"), ("England", "pound"), ("Russia", "ruble"), ("India", "rupee"),
    ("Canada", "dollar"), ("Mexico", "peso"), ("Switzerland", "franc"), ("China", "yuan"),
    ("France", "euro"), ("Germany", "euro"), ("Italy", "euro"), ("Spain", "euro"),
]


def _build_factual_task(model, task_name, pairs, template, n_batches, batch_size, seed, device):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    items = []
    for _ in range(n_batches * batch_size * 4):
        (c1, a1), (c2, a2) = rng.sample(pairs, 2)
        if a1 == a2:
            continue
        items.append((template.format(x=c1), template.format(x=c2), f" {a1}", f" {a2}"))
    return _build_pair_task(model, task_name, "factual_recall", items, n_batches, batch_size, seed, device)


def build_factual_capitals(model, n_batches=10, batch_size=24, seed=42, device=None):
    return _build_factual_task(model, "factual_capitals", _CAPITALS, "The capital of {x} is", n_batches, batch_size, seed, device or torch.device(model.cfg.device))


def build_factual_languages(model, n_batches=10, batch_size=24, seed=42, device=None):
    return _build_factual_task(model, "factual_languages", _LANGUAGES, "People in {x} speak", n_batches, batch_size, seed, device or torch.device(model.cfg.device))


def build_factual_currencies(model, n_batches=10, batch_size=24, seed=42, device=None):
    return _build_factual_task(model, "factual_currencies", _CURRENCIES, "The currency of {x} is the", n_batches, batch_size, seed, device or torch.device(model.cfg.device))


# ---------------------------------------------------------------------------
# HELD-OUT FAMILY: gender_pronoun (2 tasks)
# ---------------------------------------------------------------------------

def build_pronoun_subj(model, n_batches=10, batch_size=24, seed=42, device=None):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    m_names = [w for w, _ in _sample_single_token_words(model, _NAMES_M)]
    f_names = [w for w, _ in _sample_single_token_words(model, _NAMES_F)]
    items = []
    for _ in range(n_batches * batch_size * 4):
        m, f = rng.choice(m_names), rng.choice(f_names)
        place = rng.choice(_PLACES)
        if rng.random() < 0.5:
            items.append((f"{m} went to the {place} because", f"{f} went to the {place} because", " he", " she"))
        else:
            items.append((f"{f} went to the {place} because", f"{m} went to the {place} because", " she", " he"))
    return _build_pair_task(model, "pronoun_subj", "gender_pronoun", items, n_batches, batch_size, seed, device)


def build_pronoun_poss(model, n_batches=10, batch_size=24, seed=42, device=None):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    m_names = [w for w, _ in _sample_single_token_words(model, _NAMES_M)]
    f_names = [w for w, _ in _sample_single_token_words(model, _NAMES_F)]
    items = []
    for _ in range(n_batches * batch_size * 4):
        m, f = rng.choice(m_names), rng.choice(f_names)
        obj = rng.choice(_OBJECTS)
        if rng.random() < 0.5:
            items.append((f"{m} picked up the {obj} and put it in", f"{f} picked up the {obj} and put it in", " his", " her"))
        else:
            items.append((f"{f} picked up the {obj} and put it in", f"{m} picked up the {obj} and put it in", " her", " his"))
    return _build_pair_task(model, "pronoun_poss", "gender_pronoun", items, n_batches, batch_size, seed, device)


# ---------------------------------------------------------------------------
# HELD-OUT FAMILY: docstring_arg (2 tasks)
# ---------------------------------------------------------------------------

_PY_ARGS = ["data", "user", "item", "text", "name", "node", "file", "list", "code", "size", "rate", "path"]


def build_docstring_return(model, n_batches=10, batch_size=24, seed=42, device=None):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    args = [w for w, _ in _sample_single_token_words(model, _PY_ARGS)]
    items = []
    for _ in range(n_batches * batch_size * 3):
        a, b = rng.sample(args, 2)
        clean = f"def get_{a}({a}):\n    return"
        corrupt = f"def get_{a}({b}):\n    return"
        items.append((clean, corrupt, f" {a}", f" {b}"))
    return _build_pair_task(model, "docstring_return", "docstring_arg", items, n_batches, batch_size, seed, device)


def build_kv_lookup(model, n_batches=10, batch_size=24, seed=42, device=None):
    rng = random.Random(seed)
    device = device or torch.device(model.cfg.device)
    words = [w for w, _ in _sample_single_token_words(model, _COMMON_WORDS)]
    items = []
    for _ in range(n_batches * batch_size * 3):
        k1, v1, k2, v2 = rng.sample(words, 4)
        clean = f"{k1}={v1}, {k2}={v2}, {k1}="
        corrupt = f"{k1}={v2}, {k2}={v1}, {k1}="
        items.append((clean, corrupt, v1, v2))
    return _build_pair_task(model, "kv_lookup", "docstring_arg", items, n_batches, batch_size, seed, device)
