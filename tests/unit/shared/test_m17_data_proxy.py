# component: shared_test_suite
# role: milestone_17_integration_verification_gate
# consumes: guardian/shared/data_proxy.py
# produces: pytest_results
# db_role: none

"""Milestone 17 integration test suite (HERA-017-SUB-0).

Covers PIIRedactor (two-pass regex + field masking), AgenticDataProxy
(step interception, AST zero-trust capability gating, POSIX-atomic ATDP
trajectory persistence), and ATDPStepEvent schema validation via the
existing shared protobuf_verifier helper.

At HERA-017-SUB-0 (this commit) PIIRedactor and AgenticDataProxy are
still stubs, so every test in TestPIIRedactor and TestAgenticDataProxy
below is expected to FAIL — the required 100% RED baseline.
"""

import json
from pathlib import Path

import pytest

from guardian.shared.data_proxy import AgenticDataProxy, PIIRedactor
from guardian.shared.protobuf_verifier import validate_protobuf_message
from guardian.shared.user_workspace_pb2 import ATDPHeader, ATDPStepEvent, UserContext


class TestPIIRedactor:
    def test_sanitize_text_redacts_email(self):
        redacted, _report = PIIRedactor().sanitize_text("contact me at jane.doe@example.com")
        assert "jane.doe@example.com" not in redacted
        assert "[REDACTED_EMAIL]" in redacted

    def test_sanitize_text_redacts_ssn(self):
        redacted, _report = PIIRedactor().sanitize_text("my ssn is 123-45-6789")
        assert "123-45-6789" not in redacted
        assert "[REDACTED_SSN]" in redacted

    def test_sanitize_text_redacts_credit_card(self):
        redacted, _report = PIIRedactor().sanitize_text("card number 4111111111111111")
        assert "4111111111111111" not in redacted
        assert "[REDACTED_CARD]" in redacted

    def test_sanitize_text_redacts_jwt(self):
        jwt_like = (
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyXzEifQ.dGhpc2lzbm90YXJlYWxzaWc"
        )
        redacted, _report = PIIRedactor().sanitize_text(f"token={jwt_like}")
        assert jwt_like not in redacted
        assert "[REDACTED_JWT]" in redacted

    def test_sanitize_text_redacts_api_key(self):
        redacted, _report = PIIRedactor().sanitize_text(
            "key=sk-abcdefghijklmnopqrstuvwxyz012345"
        )
        assert "sk-abcdefghijklmnopqrstuvwxyz012345" not in redacted
        assert "[REDACTED_API_KEY]" in redacted

    def test_sanitize_text_reports_redacted_count_and_categories(self):
        _redacted, report = PIIRedactor().sanitize_text(
            "email jane@example.com and ssn 123-45-6789"
        )
        assert report["items_redacted_count"] == 2
        assert set(report["redacted_categories"]) == {"EMAIL", "SSN"}

    def test_sanitize_text_leaves_clean_text_untouched(self):
        redacted, report = PIIRedactor().sanitize_text("nothing sensitive here")
        assert redacted == "nothing sensitive here"
        assert report["items_redacted_count"] == 0

    def test_sanitize_fields_masks_known_sensitive_keys(self):
        masked = PIIRedactor().sanitize_fields({"password": "hunter2", "note": "keep me"})
        assert masked["password"] == "[REDACTED_FIELD]"
        assert masked["note"] == "keep me"

    def test_redact_applies_field_masking_to_embedded_json_before_regex_pass(self):
        """Pass 2 (sanitize_fields) must actually run as part of the path
        intercept_step calls — this is the regression guard for the bug
        where sanitize_fields was defined but never invoked anywhere,
        letting {"password": ...} reach disk in cleartext."""
        text = json.dumps({"password": "hunter2", "email": "jane@example.com"})
        redacted, report = PIIRedactor().redact(text)
        assert "hunter2" not in redacted
        assert "[REDACTED_FIELD]" in redacted
        assert "jane@example.com" not in redacted
        assert "[REDACTED_EMAIL]" in redacted
        assert report["items_redacted_count"] == 2

    def test_redact_leaves_non_json_text_to_pass_1_only(self):
        redacted, report = PIIRedactor().redact("contact jane@example.com")
        assert "jane@example.com" not in redacted
        assert "[REDACTED_EMAIL]" in redacted
        assert report["items_redacted_count"] == 1


class TestAgenticDataProxyCapabilityGating:
    def test_intercept_step_allows_a_permitted_tool_call(self, tmp_path):
        proxy = AgenticDataProxy(workspace_root=tmp_path)
        result = proxy.intercept_step(
            tenant_id="tenant_1",
            user_id="user_1",
            session_id="session_1",
            model_id="model_1",
            step_number=1,
            observation_raw="obs",
            hidden_thought="thought",
            action_name="search",
            action_payload="search('hello world')",
            action_outcome="ok",
            scalar_reward=1.0,
            permitted_tools=["search"],
        )
        assert result["status"] == "logged"

    def test_intercept_step_rejects_a_call_to_an_unpermitted_tool(self, tmp_path):
        proxy = AgenticDataProxy(workspace_root=tmp_path)
        with pytest.raises(PermissionError):
            proxy.intercept_step(
                tenant_id="tenant_1",
                user_id="user_1",
                session_id="session_1",
                model_id="model_1",
                step_number=1,
                observation_raw="obs",
                hidden_thought="thought",
                action_name="shell",
                action_payload="subprocess.run('rm -rf /')",
                action_outcome="ok",
                scalar_reward=0.0,
                permitted_tools=["search"],
            )

    def test_intercept_step_rejects_an_import_of_an_unpermitted_module(self, tmp_path):
        proxy = AgenticDataProxy(workspace_root=tmp_path)
        with pytest.raises(PermissionError):
            proxy.intercept_step(
                tenant_id="tenant_1",
                user_id="user_1",
                session_id="session_1",
                model_id="model_1",
                step_number=1,
                observation_raw="obs",
                hidden_thought="thought",
                action_name="shell",
                action_payload="import os\nos.system('ls')",
                action_outcome="ok",
                scalar_reward=0.0,
                permitted_tools=["search"],
            )

    def test_unparseable_action_payload_fails_closed_not_open(self, tmp_path):
        """Regression guard: an action_payload that isn't valid Python
        used to silently skip the audit (fail OPEN) instead of being
        rejected — the opposite of the zero-trust posture this gate
        claims. Any ast.parse failure must now raise PermissionError."""
        proxy = AgenticDataProxy(workspace_root=tmp_path)
        with pytest.raises(PermissionError):
            proxy.intercept_step(
                tenant_id="tenant_1",
                user_id="user_1",
                session_id="session_1",
                model_id="model_1",
                step_number=1,
                observation_raw="obs",
                hidden_thought="thought",
                action_name="shell",
                action_payload="this is not ( valid python at all !!",
                action_outcome="ok",
                scalar_reward=0.0,
                permitted_tools=["search"],
            )

    def test_audit_capabilities_is_a_public_standalone_gate(self):
        """query_pipeline.py calls this directly, before running the tool
        or letting any logger persist anything, so a violation can be
        rejected before any side effect happens — it must be a public
        method, not the private/staticmethod-only helper it used to be."""
        AgenticDataProxy.audit_capabilities("search('ok')", permitted_tools=["search"])
        with pytest.raises(PermissionError):
            AgenticDataProxy.audit_capabilities("shell('rm -rf /')", permitted_tools=["search"])


class TestAgenticDataProxyTrajectoryPersistence:
    def _trajectory_path(self, tmp_path: Path) -> Path:
        return (
            tmp_path
            / "memory"
            / "long_term"
            / "tenants"
            / "tenant_1"
            / "users"
            / "user_1"
            / "trajectories"
            / "trajectory_session_1.jsonl"
        )

    def _intercept_one_step(self, proxy: AgenticDataProxy, step_number: int) -> dict:
        return proxy.intercept_step(
            tenant_id="tenant_1",
            user_id="user_1",
            session_id="session_1",
            model_id="model_1",
            step_number=step_number,
            observation_raw="contact jane@example.com",
            hidden_thought="thought",
            action_name="search",
            action_payload="search('hello world')",
            action_outcome="ok",
            scalar_reward=1.0,
            permitted_tools=["search"],
        )

    def test_intercept_step_appends_an_atdp_record_to_the_trajectory_jsonl(self, tmp_path):
        proxy = AgenticDataProxy(workspace_root=tmp_path)
        self._intercept_one_step(proxy, step_number=1)

        trajectory_path = self._trajectory_path(tmp_path)
        assert trajectory_path.exists()
        lines = trajectory_path.read_text().strip().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["step_number"] == 1
        assert "jane@example.com" not in record["observation_redacted"]

    def test_intercept_step_writes_use_posix_atomic_replace(self, tmp_path):
        proxy = AgenticDataProxy(workspace_root=tmp_path)
        self._intercept_one_step(proxy, step_number=1)

        trajectory_path = self._trajectory_path(tmp_path)
        assert not trajectory_path.with_suffix(".jsonl.tmp").exists()

    def test_persisted_record_includes_redaction_report_and_pii_flag(self, tmp_path):
        """Regression guard: the computed PIIRedactionReport used to be
        validated in-memory via the protobuf round trip but never
        actually written to the persisted JSONL record, leaving an
        auditor with no way to see whether/how much PII was redacted for
        a given step."""
        proxy = AgenticDataProxy(workspace_root=tmp_path)
        self._intercept_one_step(proxy, step_number=1)

        record = json.loads(self._trajectory_path(tmp_path).read_text().strip())
        assert record["pii_redacted"] is True
        assert record["redaction_report"]["items_redacted_count"] >= 1
        assert "EMAIL" in record["redaction_report"]["redacted_categories"]
        assert record["tenant_id"] == "tenant_1"
        assert record["user_id"] == "user_1"
        assert record["session_id"] == "session_1"

    def test_successive_steps_append_rather_than_overwrite(self, tmp_path):
        proxy = AgenticDataProxy(workspace_root=tmp_path)
        self._intercept_one_step(proxy, step_number=1)
        self._intercept_one_step(proxy, step_number=2)

        lines = self._trajectory_path(tmp_path).read_text().strip().splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["step_number"] == 1
        assert json.loads(lines[1])["step_number"] == 2


class TestSchemaValidation:
    def test_atdp_step_event_round_trips_through_protobuf_verifier(self):
        event = ATDPStepEvent(
            step_number=1,
            observation_raw="raw",
            observation_redacted="redacted",
            action_name="search",
            scalar_reward=1.0,
        )
        validate_protobuf_message(event)  # must not raise

    def test_atdp_step_event_with_header_round_trips(self):
        event = ATDPStepEvent(
            header=ATDPHeader(
                trajectory_id="evt_1",
                context=UserContext(user_id="user_1", tenant_id="tenant_1", session_id="session_1"),
                model_id="model_1",
                pii_redacted=True,
            ),
            step_number=1,
            observation_raw="raw",
            observation_redacted="redacted",
            action_name="search",
            scalar_reward=1.0,
        )
        validate_protobuf_message(event)  # must not raise
