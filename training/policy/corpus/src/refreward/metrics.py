"""Query-level ranking metrics; a judged candidate pool is not exhaustive recall truth."""

import math
from numbers import Real
import random
import statistics


def summarize_pairwise(pairs):
    """Score known teacher preferences without favoring either side on a model tie."""
    credits, correct, score_ties, teacher_ties = [], 0, 0, 0
    for pair in pairs:
        target, margin = pair["target"], pair["margin"]
        if (isinstance(target, bool) or not isinstance(target, Real)
                or target not in (0., .5, 1.)
                or isinstance(margin, bool) or not isinstance(margin, Real)
                or not math.isfinite(margin)):
            raise ValueError("known preference in {0, 0.5, 1} and finite numeric margin required")
        if target == .5:
            teacher_ties += 1
            continue
        if margin == 0:
            score_ties += 1
            credits.append(.5)
        else:
            matched = (margin > 0) == (target == 1.)
            correct += int(matched)
            credits.append(float(matched))
    count = len(credits)
    return {
        "non_tie_pair_accuracy": statistics.mean(credits) if credits else None,
        "non_tie_pair_strict_accuracy": correct / count if count else None,
        "non_tie_pairs": count,
        "tie_pairs": teacher_ties,
        "non_tie_model_score_ties": score_ties,
        "non_tie_pair_accuracy_tie_policy": "exact zero margin receives 0.5 credit; no epsilon",
        "non_tie_pair_strict_tie_policy": "exact zero margin is incorrect for either preference",
    }


def ndcg(ratings, scores, ids, k=5):
    if not (len(ratings) == len(scores) == len(ids)) or not ratings or k < 1:
        raise ValueError("nonempty aligned ranking inputs required")
    if any(not math.isfinite(v) for v in [*ratings, *scores]):
        raise ValueError("ranking inputs must be finite")
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], str(ids[i])))
    gain = lambda r: 2 ** (r - 1) - 1
    dcg = sum(gain(ratings[i]) / math.log2(j + 2) for j, i in enumerate(order[:k]))
    ideal = sum(gain(r) / math.log2(j + 2) for j, r in enumerate(sorted(ratings, reverse=True)[:k]))
    return dcg / ideal if ideal > 0 else None


def summarize_ranking(queries):
    result = {}
    for method in ("text", "joint", "refreward"):
        values, top, relevance, ties = [], [], [], []
        unknown_selected, candidate_count, rated_count, pool_count = 0, 0, 0, 0
        for q in queries:
            rows = q["candidates"]
            if not rows:
                continue
            pool_count += 1
            candidate_count += len(rows)
            known = [r for r in rows if r["rating"] is not None]
            rated_count += len(known)
            scores = [r[method] for r in rows]
            order = sorted(range(len(rows)), key=lambda i: (-scores[i], str(rows[i]["candidate"])))
            chosen = rows[order[0]]
            score = (ndcg([r["rating"] for r in known], [r[method] for r in known],
                          [r["candidate"] for r in known], k=5) if known else None)
            if score is not None:
                values.append(score)
            if chosen["rating"] is None:
                unknown_selected += 1
            else:
                top.append(chosen["rating"])
            if chosen["rating"] is not None and all(v is not None for v in chosen["gates"]):
                relevance.append(float(chosen["rating"] >= 4 and chosen["gates"] == [1., 1.]))
            ties.append(sum(abs(v - scores[order[0]]) <= 1e-6 for v in scores))
        mean = lambda x: statistics.mean(x) if x else None
        result[method] = {"ndcg_at_5": mean(values), "ndcg_query_count": len(values),
                          "top1_teacher_rating": mean(top), "top1_relevant_fraction": mean(relevance),
                          "top1_relevance_query_count": len(relevance),
                          "mean_top_score_tie_count": mean(ties), "query_count": pool_count,
                          "top1_known_rating_query_count": len(top),
                          "top1_unknown_rating_query_count": unknown_selected,
                          "candidate_count": candidate_count, "known_rating_count": rated_count,
                          "ndcg_scope": "known-rating subset only; unknown ratings are not zero",
                          "top1_scope": "select from entire supplied pool before inspecting labels"}
    result["scope"] = "judged candidate pools only; not full-bank precision or control success"
    return result


def paired_bootstrap_difference(query_values, *, seed=0, draws=2000):
    """Resample queries, never correlated repeated judgments as independent samples."""
    if not query_values:
        return {"mean": None, "interval95": None, "queries": 0}
    rng = random.Random(seed)
    values = sorted(statistics.mean(rng.choices(query_values, k=len(query_values))) for _ in range(draws))
    return {"mean": statistics.mean(query_values),
            "interval95": [values[int(.025 * draws)], values[min(draws - 1, int(.975 * draws))]],
            "queries": len(query_values), "resampling_unit": "query",
            "interval_type": "descriptive percentile bootstrap, not a reliability guarantee"}


def paired_rollout_summary(records):
    """Validate genuine matched rollouts; teacher scores cannot enter this schema."""
    groups = {}
    for row in records:
        required = ("query_id", "seed", "method", "success", "policy_sha256",
                    "environment_sha256", "initial_state_sha256", "rollout_sha256")
        if any(k not in row for k in required) or type(row["success"]) is not bool:
            raise ValueError("real simulator rollout identities and boolean outcome required")
        if row["method"] not in ("joint", "refreward"):
            raise ValueError("paired control comparison requires joint/refreward methods")
        key = (row["query_id"], row["seed"])
        entry = groups.setdefault(key, {})
        if row["method"] in entry:
            raise ValueError("duplicate rollout condition")
        entry[row["method"]] = row
    diffs = []
    for pair in groups.values():
        if set(pair) != {"joint", "refreward"}:
            raise ValueError("unmatched rollout cannot count toward paired benefit")
        a, b = pair["joint"], pair["refreward"]
        if any(a[k] != b[k] for k in ("policy_sha256", "environment_sha256", "initial_state_sha256")):
            raise ValueError("policy/environment/initial state differs across methods")
        diffs.append(float(b["success"]) - float(a["success"]))
    return {"paired_rollouts": len(diffs), "success_rate_difference": statistics.mean(diffs) if diffs else None,
            "actual_control_evidence": bool(diffs)}
