# component: acs_guardian
# role: acs_guardian_ocsf_trace_emission
# consumes: specification/acs/v0.1.0/trace/ocsf-mapping.json, otel-mapping.json (as data below),
#           guardian/shared/acs/keyring.py (inside_forbidden)
# produces: TraceSink, NullTrace, step_events, STEP_CLASSES
# db_role: append_only_jsonl

"""ACS-Trace (F16-T17; P-T applicable per the user's F16 brief): OCSF events
for every evaluated step and every decision (conformance.md ACS-Trace 1-3;
trace/events.md). OCSF needs no new dependency (OpenTelemetry isn't declared
in the project); the ServerHello says `trace_emission.ocsf_enabled: true`.

**Events per step:**
1. the step's activity event, its class from the pinned ocsf-mapping.json
   (`STEP_CLASSES`), carrying in `unmapped` the step's required attributes
   from otel-mapping.json (acs.session.id, gen_ai.tool.name, acs.capability,
   acs.exit_status, acs.results.count, acs.memory_store.name, acs.turn.id,
   ...), populated from the payload;
2. a Detection Finding (2004) for the decision, every disposition including
   allow, with `severity_id` by the pinned severity_mapping, the evaluator
   (deterministic, the bundle id and version), reasoning when present,
   reason codes, and the published chain_hash.
Both carry the payload's provenance facts as `enrichments` named
`acs_provenance_origin`, `acs_provenance_source_id` and
`acs_provenance_lineage_depth` (ocsf-mapping.json provenance_metadata).

**Redaction.** No content value ever enters an event: only identifiers,
counts, origins, source ids, decisions and the Guardian's own fixed
reasoning text. No key, signature or request body.

**Never blocking (FC13).** `TraceSink.emit` only enqueues (bounded); a
daemon thread appends JSON lines. A full queue drops the event and a failed
write loses it; each is counted (`stats()`), logged, and changes nothing:
the decision was made and returned before the sink ran. Lost trace evidence
is a recorded loss, not a pass.

**Where (R-20, R-23).** The path must be absolute and, resolved, outside
the repository and every forbidden directory, at start and again before
each write: a symlink repointed later fails the write, which is counted
like any other. On POSIX the resolved file is opened without following a
final link (O_NOFOLLOW); Windows has no such flag. The folders above the
file can still be swapped between the check and the open, so whoever can
write them must be trusted (D-2d, R-36)."""

import json
import logging
import os
import queue
import threading
import time
from pathlib import Path

from guardian.shared.acs.keyring import FORBIDDEN_DIRS, inside_forbidden

logger = logging.getLogger(__name__)
STEP_CLASSES = {
    "steps/sessionStart": (3002, "Authentication", 1),
    "steps/sessionEnd": (3002, "Authentication", 2),
    "steps/userMessage": (6002, "Application Activity", 0),
    "steps/agentResponse": (6002, "Application Activity", 0),
    "steps/turnStart": (6002, "Application Activity", 0),
    "steps/turnEnd": (6002, "Application Activity", 0),
    "steps/toolCallRequest": (1007, "Process Activity", 0),
    "steps/toolCallResult": (1007, "Process Activity", 0),
    "steps/knowledgeRetrieval": (6005, "Datastore Activity", 0),
    "steps/memoryStore": (6005, "Datastore Activity", 0),
    "steps/memoryContextRetrieval": (6005, "Datastore Activity", 0),
    "agbom/snapshot": (5001, "Inventory Info", 0), "agbom/changed": (5001, "Inventory Info", 0),
}
SEVERITY = {"allow": 1, "modify": 2, "ask": 3, "defer": 3, "deny": 4}
_APPEND = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)


def _content_types(items) -> list:
    return sorted({item.get("type", "text") for item in items})


def step_attributes(method: str, payload: dict, metadata: dict) -> dict:
    """The otel-mapping.json required attributes for a step, from its payload."""
    attributes = {"acs.session.id": metadata["session_id"], "acs.agent.id": metadata["agent_id"]}
    if "turn_id" in metadata:
        attributes["acs.turn.id"] = metadata["turn_id"]
    tool = (payload.get("tool") or {}).get("name")
    store = (payload.get("memory_store") or {}).get("name")
    extra = {
        "steps/userMessage": lambda: {"acs.content.types": _content_types(payload["content"])},
        "steps/agentResponse": lambda: {"acs.content.types": _content_types(payload["content"])},
        "steps/toolCallRequest": lambda: {"gen_ai.tool.name": tool,
                                          "acs.capability": payload.get("capability", ""),
                                          "acs.operation": payload.get("operation", "")},
        "steps/toolCallResult": lambda: {"gen_ai.tool.name": tool,
                                         "acs.exit_status": payload["exit_status"]},
        "steps/knowledgeRetrieval": lambda: {"acs.source.type": (payload.get("source") or {}).get(
            "type", "other"), "acs.results.count": len(payload["results"])},
        "steps/memoryStore": lambda: {"acs.memory_store.name": store,
                                      "acs.operation": payload.get("operation", "")},
        "steps/memoryContextRetrieval": lambda: {"acs.memory_store.name": store,
                                                 "acs.results.count": len(payload["results"])},
        "steps/turnStart": lambda: {"acs.turn.id": payload["turn_id"],
                                    "acs.turn.triggered_by": payload["triggered_by"]},
        "steps/turnEnd": lambda: {"acs.turn.id": payload["turn_id"],
                                  "acs.turn.outcome": payload["outcome"]},
        "steps/sessionEnd": lambda: {"acs.session.reason": payload["reason"]},
        "agbom/snapshot": lambda: {"acs.agbom.format": "canonical",
                                   "acs.agbom.component_count": len(
                                       payload["agbom"]["components"])},
        "agbom/changed": lambda: {"acs.agbom.format": "canonical",
                                  "acs.agbom.change_reason": payload.get("reason", "")},
    }.get(method)
    if extra is not None:
        attributes.update(extra())
    return attributes


def _enrichments(provenance: list, depth_of) -> list:
    found = []
    for item in provenance:
        found.append({"name": "acs_provenance_origin", "value": item["origin"]})
        if "source_id" in item:
            found.append({"name": "acs_provenance_source_id", "value": item["source_id"]})
        found.append({"name": "acs_provenance_lineage_depth",
                      "value": depth_of(item["provenance_id"])})
    return found


def step_events(*, method, request_id, metadata, payload, decision, reasoning, reason_codes,
                provenance, depth_of, chain_hash, policy) -> list:
    millis = int(time.time() * 1000)
    class_uid, class_name, activity = STEP_CLASSES.get(method, (6002, "Application Activity", 0))
    product = {"name": "Guardian demo", "vendor_name": "guardian-demo"}
    meta = {"version": "1.5.0", "product": product, "uid": request_id,
            "correlation_uid": metadata["session_id"]}
    enrichments = _enrichments(provenance, depth_of)
    activity_event = {
        "class_uid": class_uid, "class_name": class_name, "category_uid": class_uid // 1000,
        "activity_id": activity, "type_uid": class_uid * 100 + activity, "time": millis,
        "severity_id": 1, "metadata": meta, "enrichments": enrichments,
        "unmapped": {"acs.method": method, **step_attributes(method, payload, metadata)},
    }
    finding = {
        "class_uid": 2004, "class_name": "Detection Finding", "category_uid": 2,
        "activity_id": 1, "type_uid": 200401, "time": millis,
        "severity_id": SEVERITY[decision], "metadata": meta, "enrichments": enrichments,
        "finding": {"title": f"ACS decision {decision} on {method}", "uid": request_id},
        "evidences": [{"acs.chain_hash": chain_hash, "acs.reason_codes": list(reason_codes)}],
        "verdict_id": 99, "verdict": decision,
        "unmapped": {"acs.decision": decision, "acs.evaluator": "deterministic",
                     "acs.evaluator_version": policy, "acs.method": method},
    }
    if reasoning:
        finding["unmapped"]["acs.reasoning"] = reasoning
    return [activity_event, finding]


class NullTrace:
    def emit(self, events: list) -> None:
        pass

    def stats(self) -> dict:
        return {"emitted": 0, "dropped": 0, "failed": 0}


class TraceSink:
    def __init__(self, path, *, forbidden_dirs: tuple = FORBIDDEN_DIRS, capacity: int = 4096):
        self._path = Path(path)
        if not self._path.is_absolute():
            raise ValueError("the trace file path must be absolute")
        self._forbidden = forbidden_dirs
        self._where()
        self._queue: queue.Queue = queue.Queue(maxsize=capacity)
        self._counts = {"emitted": 0, "dropped": 0, "failed": 0}
        self._lock = threading.Lock()
        threading.Thread(target=self._run, name="acs-trace-sink", daemon=True).start()

    def _where(self) -> Path:
        resolved = self._path.resolve()
        if inside_forbidden(resolved, self._forbidden):
            raise ValueError("the trace file must live outside the repository")
        return resolved

    def _count(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._counts[name] += n

    def emit(self, events: list) -> None:
        try:
            self._queue.put_nowait(events)
        except queue.Full:
            self._count("dropped", len(events))
            logger.warning("ACS trace queue full: %d events dropped", len(events))

    def _run(self) -> None:
        while True:
            events = self._queue.get()
            try:
                with open(os.open(self._where(), _APPEND, 0o666), "a", encoding="utf-8",
                          newline="\n") as handle:
                    for event in events:
                        handle.write(json.dumps(event, sort_keys=True) + "\n")
                self._count("emitted", len(events))
            except Exception as exc:  # the sink never reaches enforcement
                self._count("failed", len(events))
                logger.warning("ACS trace sink failed (%s): %d events lost",
                               type(exc).__name__, len(events))
            finally:
                self._queue.task_done()

    def flush(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.01)
        return not self._queue.unfinished_tasks

    def stats(self) -> dict:
        with self._lock:
            return dict(self._counts)
