# component: acs_guardian
# role: acs_guardian_response_redaction_rule
# consumes: guardian/acs_guardian/bundle.py, guardian/acs_guardian/verdict.py
# produces: check_content
# db_role: none

"""MODIFY on agentResponse: secret-shaped tokens are redacted before the
answer reaches the user (F16-T05; pinned §6.3).

The bundle's SECRET_PATTERNS (private-key blocks, `sk-` API keys, AWS access
key ids, GitHub tokens, JWT-shaped tokens) are masked in every string inside
each content value (a text, or a delivered retrieval result's fields). The
result is one MODIFY of the structured-edit shape: one redaction per
affected string, `path` its JSON pointer (`/content/<i>/value[/...]`, RFC
6901 escaping) and `replacement` the masked text. Paths are distinct leaves,
so they are disjoint, as §6.3 requires; there are no parameter_overrides and
no modified_content. A MODIFY applies only when every other rule allows."""

from typing import Iterator, Optional

from guardian.acs_guardian.bundle import SECRET_PATTERNS
from guardian.acs_guardian.verdict import Step, Verdict, modify

MASK = "[REDACTED]"


def _masked(text: str) -> str:
    for pattern in SECRET_PATTERNS:
        text = pattern.sub(MASK, text)
    return text


def _escape(name: str) -> str:
    return name.replace("~", "~0").replace("/", "~1")


def _strings(value, path: str) -> Iterator[tuple[str, str]]:
    if type(value) is str:
        yield path, value
    elif type(value) is dict:
        for name, member in value.items():
            yield from _strings(member, f"{path}/{_escape(name)}")
    elif type(value) is list:
        for index, member in enumerate(value):
            yield from _strings(member, f"{path}/{index}")


def check_content(step: Step) -> Optional[Verdict]:
    if step.method != "steps/agentResponse":
        return None
    redactions = []
    for index, item in enumerate(step.payload["content"]):
        for path, text in _strings(item["value"], f"/content/{index}/value"):
            masked = _masked(text)
            if masked != text:
                redactions.append({"path": path, "replacement": masked})
    if not redactions:
        return None
    return modify("content", "secret-redaction", "secret-shaped text was redacted from the "
                  "answer", {"redactions": redactions}, "secret_redacted")
