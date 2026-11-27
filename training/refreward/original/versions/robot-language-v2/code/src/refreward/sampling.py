"""Seeded, split-legal annotation sampling; strata never enter teacher requests."""

import random

from .retrieval import legal_candidates


def sample_candidates(query, bank, text_scores, joint_scores, *, seed, smoke=False):
    allowed, excluded = legal_candidates(query, bank, smoke=smoke)
    rng = random.Random(seed)
    text_rank = sorted(allowed, key=lambda i: (-float(text_scores[i]), bank[i].episode_hash))
    joint_rank = sorted(allowed, key=lambda i: (-float(joint_scores[i]), bank[i].episode_hash))
    text_top = set(text_rank[:256])
    joint_top = set(joint_rank[:256])
    random_pool = allowed.copy()
    rng.shuffle(random_pool)
    pools = [
        ("high_text_high_joint", [i for i in joint_rank if i in text_top], 64),
        ("high_text_lower_joint", [i for i in text_rank if i not in joint_top], 32),
        ("high_joint_lower_text", [i for i in joint_rank if i not in text_top], 16),
        ("seeded_random", random_pool, 16),
    ]
    selected, seen = [], set()
    for name, pool, count in pools:
        added = 0
        for i in pool:
            if i in seen:
                continue
            selected.append({"index": i, "stratum": name})
            seen.add(i)
            added += 1
            if added == count:
                break
    for i in text_rank:
        if len(selected) >= min(128, len(allowed)):
            break
        if i not in seen:
            selected.append({"index": i, "stratum": "deduplicated_shortage_refill"})
            seen.add(i)
    return {"seed": seed, "selected": selected, "excluded": excluded,
            "target_count": 128, "actual_count": len(selected)}


def sample_pairs(candidates, ratings, *, seed, count=64):
    rng = random.Random(seed)
    pairs = [(a, b) for j, a in enumerate(candidates) for b in candidates[j + 1:]]
    rng.shuffle(pairs)
    known = [p for p in pairs if ratings.get(p[0]) is not None and ratings.get(p[1]) is not None]
    close = sorted(known, key=lambda p: abs(ratings[p[0]] - ratings[p[1]]))
    separated = sorted(known, key=lambda p: -abs(ratings[p[0]] - ratings[p[1]]))
    result, seen = [], set()
    for pool, quota in ((close, count // 2), (separated, count - count // 2), (pairs, count)):
        added = 0
        for pair in pool:
            if pair in seen:
                continue
            result.append(pair)
            seen.add(pair)
            added += 1
            if added >= quota or len(result) >= count:
                break
        if len(result) >= count:
            break
    return result

