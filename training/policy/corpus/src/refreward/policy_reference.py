"""Explicit bridge to a policy's reference descriptor, never to robot execution."""

from dataclasses import asdict, dataclass
import math

from .schema import digest


@dataclass(frozen=True)
class PolicyReference:
    episode_id: int
    prompt: str
    length: int
    video_path: str
    combined_score: float | None
    score_kind: str
    receipt_sha256: str
    catalog_sha256: str
    text_score: float | None = None
    scene_score: float | None = None
    requires_policy_preprocessing: bool = True
    execution_authorized: bool = False

    def to_dict(self):
        return asdict(self)


def check_policy_membership(session, *, eligible_episode_ids, excluded_episode_ids=()):
    eligible, excluded = tuple(eligible_episode_ids), tuple(excluded_episode_ids)
    if any(type(i) is not int or i < 0 for i in (*eligible, *excluded)):
        raise ValueError("policy reference membership must contain exact nonnegative integer IDs")
    members = set(session.retriever.members)
    if not members <= set(eligible) or members & set(excluded):
        raise ValueError("policy eligibility must be applied before recall; post-hoc reference filtering is forbidden")
    if session.catalog is None or not {"joint", "eef"} <= set(session.catalog.value["datasets"]):
        raise ValueError("paired joint/EEF reference catalog is required for this policy bridge")


def from_runtime_result(session, result, *, eligible_episode_ids, excluded_episode_ids=(),
                        expected_method="refreward"):
    """Convert an audited runtime receipt to the existing policy descriptor shape."""
    check_policy_membership(session, eligible_episode_ids=eligible_episode_ids,
                            excluded_episode_ids=excluded_episode_ids)
    session._unchanged()
    if (expected_method not in ("refreward", "joint")
            or result.get("method") != expected_method or result.get("runtime_sha256") != session.identity
            or result.get("fallback_performed") is not False or result.get("execution_authorized") is not False
            or digest({k: v for k, v in result.items() if k != "sha256"}) != result.get("sha256")):
        raise ValueError("wrong method, changed receipt or implicit fallback at the policy boundary")
    session._validate_reference(result)
    selected = result.get("research_top1")
    if selected is None or not result["raw_reference_ready"]:
        raise ValueError("no verified raw reference available for the policy")
    rows = [r for r in result["ranking"] if r["episode"] == selected]
    if len(rows) != 1:
        raise ValueError("selected reference is not uniquely present in the ranking")
    row = rows[0]
    if expected_method == "refreward":
        eligible = [r for r in result["ranking"] if r["required_evidence_valid"]]
        if not eligible or eligible[0]["episode"] != selected or not math.isfinite(row["reward"]):
            raise ValueError("selected reference is not the declared eligible reward Top1")
        score, kind = row["reward"], "learned_refreward"
    else:
        if not result["joint_pool"] or selected != result["joint_pool"][0]:
            raise ValueError("joint comparator did not select its declared recall Top1")
        # A reward is not a joint similarity. Do not invent unavailable component scores.
        score, kind = None, "joint_comparator_score_not_exported"
    handle = session.catalog.resolve(selected)
    return PolicyReference(
        episode_id=selected, prompt=handle.instruction, length=handle.length,
        video_path=str(handle.video_paths[handle.primary_camera]),
        combined_score=score, score_kind=kind, receipt_sha256=result["sha256"],
        catalog_sha256=handle.catalog_sha256)


def retrieve_for_policy(session, instruction, initial_rgb, *, request_id, camera_group,
                        eligible_episode_ids, excluded_episode_ids=(), method="refreward"):
    """Call once at episode initialization; keep the returned reference fixed thereafter."""
    eligible_episode_ids, excluded_episode_ids = tuple(eligible_episode_ids), tuple(excluded_episode_ids)
    check_policy_membership(session, eligible_episode_ids=eligible_episode_ids,
                            excluded_episode_ids=excluded_episode_ids)
    result = session.select_rgb(
        instruction, initial_rgb, request_id=request_id, camera_group=camera_group, method=method)
    return from_runtime_result(
        session, result, eligible_episode_ids=eligible_episode_ids,
        excluded_episode_ids=excluded_episode_ids, expected_method=method), result
