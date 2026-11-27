"""Frame-ID-only confirmation labels; original teacher/schema files stay frozen."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .corpus_supervision import masked_pointwise
from .schema import PointwiseLabel, StrictModel, digest, file_hash
from .structured import strict_wire_schema
from .teacher import Teacher, has_refusal, image_content, wire_rubric


SCHEMA_VERSION = "refreward-confirmation-frame-support-v1"
PROMPT_VERSION = "refreward-confirmation-rubric-v1"
WIRE = "png-panels2-v1"
RUBRIC = wire_rubric(WIRE).replace(
    "schema_version=refreward-teacher-v2-astra; prompt_version=refreward-rubric-v2-astra;",
    f"schema_version={SCHEMA_VERSION}; prompt_version={PROMPT_VERSION};",
) + """
This is a blinded confirmation judgment. No retrieval method, rank, model score,
episode outcome or query future is supplied. The rating definitions are unchanged.
In supports, cite packet and supplied frame_ids only; do not generate timestamps.
The exact start/end times will be derived from those cited source frames.
All six factors, gates, uncertainty and correspondence semantics remain unchanged.
"""


class FrameSupport(StrictModel):
    packet: Literal["query", "candidate"]
    frame_ids: Annotated[list[str], Field(min_length=1)]

    @model_validator(mode="after")
    def unique(self):
        if len(self.frame_ids) != len(set(self.frame_ids)):
            raise ValueError("support frame IDs must be unique")
        return self


class ConfirmationLabel(PointwiseLabel):
    schema_version: Literal["refreward-confirmation-frame-support-v1"]
    prompt_version: Literal["refreward-confirmation-rubric-v1"]
    supports: list[FrameSupport]


def derived_label(packet, label):
    """Return a marked-compatible in-memory view, never rewrite the API response."""
    if len(packet.candidates) != 1 or label.evidence_sha256 != digest(packet):
        raise ValueError("confirmation requires an exactly bound pointwise packet")
    frames = {
        "query": {packet.query.initial.frame_id: packet.query.initial},
        "candidate": {f.frame_id: f for f in packet.candidates[0].process},
    }
    supports = []
    for support in label.supports:
        if any(fid not in frames[support.packet] for fid in support.frame_ids):
            raise ValueError("support cites unseen evidence")
        times = [frames[support.packet][fid].timestamp for fid in support.frame_ids]
        supports.append({**support.model_dump(), "start_time": min(times), "end_time": max(times)})
    value = label.model_dump()
    value.update(schema_version="refreward-teacher-v2-astra",
                 prompt_version="refreward-rubric-v2-astra", supports=supports)
    return packet.validate_label(PointwiseLabel.model_validate(value))


def confirmation_targets(packet, labels):
    if len(labels) != 3:
        raise ValueError("three independent ordinary judgments required")
    return masked_pointwise(packet, [derived_label(packet, label) for label in labels])


def response_label(raw):
    text = "".join(part["text"] for item in raw.get("output", [])
                   if isinstance(item, dict) for part in item.get("content", [])
                   if isinstance(part, dict) and part.get("type") == "output_text")
    return ConfirmationLabel.model_validate_json(text)


def terminal_replacement_allowed(directory):
    directory = Path(directory)
    dispatches = [json.loads(p.read_text()) for p in directory.glob("dispatch-*.json")]
    if not dispatches or any(d["outcome"] == "in_flight" for d in dispatches):
        return False
    last = max(dispatches, key=lambda d: d["attempt"])
    rejected = directory / "rejected.json"
    invalid = (json.loads(rejected.read_text()).get("reason") == "schema_or_evidence"
               if rejected.is_file() else False)
    return last.get("http_status") in (408, 429, 500, 502, 503, 504) or invalid


def request_identity(packet, repetition, policy, *, generation=0):
    if (len(packet.candidates) != 1 or type(repetition) is not int or repetition not in (0, 1, 2)
            or type(generation) is not int or generation not in (0, 1, 2)):
        raise ValueError("bounded three-vote pointwise confirmation required")
    schema = strict_wire_schema(ConfirmationLabel)
    schema["properties"]["evidence_sha256"] = {"type": "string", "enum": [digest(packet)]}
    body = {
        "schema": "refreward-confirmation-request-v1",
        "transport": policy.model_dump(mode="json"),
        "evidence_sha256": digest(packet), "repetition": repetition, "generation": generation,
        "prompt_sha256": digest(RUBRIC), "wire": WIRE, "response_schema": schema,
        "settings": {"reasoning": {"effort": "medium"}, "max_output_tokens": 8192,
                     "store": False, "tools": []},
        "support_time_derivation": "min/max exact source timestamp of cited frame IDs",
        "query_future_used": False, "method_identity_supplied": False,
    }
    return digest(body), body


class ConfirmationTeacher(Teacher):
    """Reuse only protected transport/writer utilities, not frozen request identities."""

    def accepted(self, packet, repetition, *, generation=0):
        key, metadata = request_identity(packet, repetition, self.policy, generation=generation)
        directory = self.root / key
        record = json.loads((directory / "accepted.json").read_text())
        raw_path = directory / "response.json"
        raw = json.loads(raw_path.read_text())
        label = ConfirmationLabel.model_validate(record["label"])
        if (record["request"] != metadata or file_hash(raw_path) != record["response_sha256"]
                or raw.get("status") != "completed" or has_refusal(raw)
                or raw.get("model") not in self.policy.expected_response_models
                or record["actual_model"] != raw["model"]
                or record["label_sha256"] != digest(label)
                or response_label(raw) != label
                or record["route_verification_sha256"] != self.policy.verify_route()):
            raise ValueError("confirmation accepted-response provenance mismatch")
        derived_label(packet, label)
        return label, {
            "request_sha256": key, "repetition": repetition, "generation": generation,
            "accepted_path": str(directory / "accepted.json"),
            "accepted_sha256": file_hash(directory / "accepted.json"),
            "response_sha256": record["response_sha256"],
        }

    def annotate_confirmation(self, packet, repetition, *, generation=0):
        self.policy.validate_environment()
        verification = self.policy.verify_route()
        key, metadata = request_identity(packet, repetition, self.policy, generation=generation)
        directory = self.root / key
        directory.mkdir(exist_ok=True, mode=0o700)
        if (directory / "accepted.json").exists():
            return self.accepted(packet, repetition, generation=generation)
        lock = directory / "request.lock"
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump({"pid": os.getpid(), "request_sha256": key}, stream)
        self._write(directory / "request.json", metadata)
        wire = {
            "model": self.policy.request_model, "instructions": RUBRIC,
            "input": [{"role": "user", "content": image_content(packet, image_wire_version=WIRE)}],
            "text": {"format": {"type": "json_schema", "name": "ConfirmationLabel",
                                "strict": True, "schema": metadata["response_schema"]}},
            **metadata["settings"],
        }
        self._write(directory / "wire-request.json", wire)
        for attempt in range(3):
            dispatch = {
                "request_sha256": key, "wire_payload_sha256": digest(wire), "attempt": attempt,
                "started_unix": time.time(), "outcome": "in_flight",
            }
            self._write(directory / f"dispatch-{attempt}.json", dispatch)
            try:
                response = self.client.responses.create(**wire, extra_headers={"Idempotency-Key": key})
            except Exception as error:
                status = getattr(error, "status_code", None)
                dispatch.update(outcome="request_error", http_status=status,
                                ambiguous=status is None or status >= 500, completed_unix=time.time())
                self._write(directory / f"dispatch-{attempt}.json", dispatch)
                self._write(directory / f"attempt-{attempt}.json", {
                    "error_type": type(error).__name__, "http_status": status,
                    "request_sha256": key, "accepted": False,
                })
                if status != 429 or attempt == 2:
                    raise RuntimeError(
                        f"confirmation request failed ({type(error).__name__}); no label accepted") from None
                time.sleep(min(8, 2 ** attempt))
            else:
                dispatch.update(outcome="response_received", completed_unix=time.time())
                self._write(directory / f"dispatch-{attempt}.json", dispatch)
                break
        raw = response.model_dump(mode="json")
        self._write(directory / "response.json", raw)
        if response.status != "completed" or response.model not in self.policy.expected_response_models or has_refusal(raw):
            self._write(directory / "rejected.json", {
                "reason": "incomplete_wrong_model_or_refusal", "actual_model": response.model,
                "status": response.status, "request_sha256": key,
            })
            raise RuntimeError("confirmation identity/completion/refusal validation failed")
        try:
            label = ConfirmationLabel.model_validate_json(response.output_text)
            derived_label(packet, label)
        except ValueError:
            self._write(directory / "rejected.json", {
                "reason": "schema_or_evidence", "request_sha256": key,
            })
            raise RuntimeError("confirmation schema/evidence validation failed") from None
        self._write(directory / "accepted.json", {
            "request": metadata, "label": label.model_dump(), "label_sha256": digest(label),
            "response_sha256": file_hash(directory / "response.json"), "response_id": response.id,
            "actual_model": response.model, "request_model": self.policy.request_model,
            "routed_model": self.policy.routed_model,
            "route_verification_sha256": verification,
            "source_support_timestamps_generated": False,
        })
        lock.unlink()
        return self.accepted(packet, repetition, generation=generation)

    def vote(self, packet, repetition):
        """Bounded terminal replacements; ambiguous in-flight records stop the worker."""
        replacements = []
        for generation in range(3):
            key, _ = request_identity(packet, repetition, self.policy, generation=generation)
            directory = self.root / key
            if (directory / "accepted.json").exists():
                label, reference = self.accepted(packet, repetition, generation=generation)
                return label, {**reference, "replacements": replacements}
            if (directory / "request.lock").exists():
                if not terminal_replacement_allowed(directory):
                    raise RuntimeError("nonreplaceable confirmation dispatch requires reconciliation")
                replacements.append({"request_sha256": key, "possible_prior_charge": True})
                continue
            try:
                label, reference = self.annotate_confirmation(packet, repetition, generation=generation)
                return label, {**reference, "replacements": replacements}
            except RuntimeError:
                if not terminal_replacement_allowed(directory):
                    raise
                replacements.append({"request_sha256": key, "possible_prior_charge": True})
        raise RuntimeError("confirmation replacement budget exhausted; no automatic exclusions")
