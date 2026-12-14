"""What the Pyodide run (the browser mode, D-3d R-54) leaves out, each with its reason.
Read only by `tests/conftest.py`, and only under `sys.platform == "emscripten"`.

- `COLLECT_IGNORE`: test files that can't be imported under Pyodide, so they are never
  collected (a skip can't reach a file that fails at import). Paths are relative to
  `tests/`.
- `SKIP`: tests that import but need what Pyodide hasn't got, or that meet a
  difference the D-3d report traces (`FILE_MODES`). A key is a node id, or a test's
  name for all its parametrised cases; never a whole file, so a test added later
  isn't skipped unreviewed.
- `stale_entries`: the keys and paths that name nothing in the source, which stop
  the run."""

import ast
from pathlib import Path

_NO_THREAD = "no thread starts under Pyodide (RuntimeError: can't start new thread)"
TRACE_THREAD = ("builds a server-mode Guardian with a trace file; its TraceSink starts a "
                "writer thread (guardian/acs_guardian/trace.py:173). " + _NO_THREAD)
THREADS = "the test starts its own threads. " + _NO_THREAD
HTTP = "the HTTP adapter: a server thread and a trace thread. " + _NO_THREAD
WORKER_PATH = ("imports the worker's model path (hardware_scheduler), which reaches redis; "
               "the query path is outside the browser mode (plan rev 3)")
FIT_RESERVATION = ("imports hardware_scheduler and model_reservations, which reach redis "
                   "(D-3 prompt d.1: skipped by name, not fixed)")
FILE_MODES = ("Pyodide's file system creates files 0o666 (umask 0; os.umask has no effect), "
              "so load_policy_file's early file-mode check (policy_file.py:202) refuses "
              "before the symlink cap is reached; still a refusal, another reason")

QUERY_PATH = ("imports the query path (guard.py:82, guard_steps, query_worker_hop), which "
              "reaches redis; the query path is outside the browser mode (plan rev 3)")
FASTAPI = "imports fastapi (the HTTP API), which the browser mode hasn't got"
PROTOBUF = "imports query_memory, whose user_workspace_pb2 needs google.protobuf"
GIT = ("runs git through subprocess, which Pyodide can't start; the page's build runs "
       "under CPython only")
WORKFLOW = ("reads .github/workflows/pages.yml, a CI file the Pyodide run doesn't copy; the "
            "workflow runs on Ubuntu under CPython only")
CI = ("reads .github/workflows/ci.yml, a CI file the Pyodide run doesn't copy (D-5a)")
TOOLS = ("loads tools/pyodide/, which the Pyodide run doesn't copy; those tools run under "
         "CPython and Node, around Pyodide (D-5a)")
PACKAGE_TOOL = ("loads tools/package/, which the Pyodide run doesn't copy; the package "
                "check runs under CPython, after the build (D-5b)")
SOCKET = "serves on a 127.0.0.1 socket from a server thread. " + _NO_THREAD
LISTEN = ("listens on a 127.0.0.1 socket: under Node, Pyodide's listen() needs the 'ws' "
          "module and stops the whole run with a fatal error (9 Dec 2026, D-5b audit)")
DEVCONTAINER = ("reads .devcontainer/devcontainer.json, which the Pyodide run doesn't "
                "copy; the dev container is a CPython environment (D-5b)")
README_PATHS = ("checks files under docs/, tools/ and .github/, which the Pyodide run "
                "doesn't copy; the README's text is checked under Pyodide too (D-5c)")
WRITE_UP = ("reads docs/write-up.md, which the Pyodide run doesn't copy; the README and "
            "PROVENANCE.md checks run under Pyodide too (D-6b)")

COLLECT_IGNORE = {
    "unit/acs_client/test_p4_sec_f16_failure_cases.py": QUERY_PATH,
    "unit/acs_client/test_p4_sec_f16_review_fixes.py": QUERY_PATH,
    "unit/acs_client/test_p4_sec_f16_t09_t11_pipeline.py": QUERY_PATH,
    "unit/acs_client/test_s2_04a_review_fixes.py": QUERY_PATH,
    "unit/acs_client/test_p4_sec_f16_t06_handshake.py": FASTAPI,
    "unit/acs_client/test_s2_04a_step_gate_plugin.py": FASTAPI,
    "unit/acs_client/test_p4_sec_f16_review2_fixes.py": PROTOBUF,
}

SKIP = {
    "tests/unit/acs_client/test_p4_sec_f16_profiles.py::test_a_none_producer_is_refused_at_the_handshake":
        TRACE_THREAD,
    "tests/unit/acs_client/test_p4_sec_f16_profiles.py::test_a_silent_model_swap_is_denied_and_a_reported_one_decided":
        TRACE_THREAD,
    "tests/unit/acs_client/test_p4_sec_f16_profiles.py::test_an_inventory_policy_cant_trust_is_denied":
        TRACE_THREAD,
    "tests/unit/acs_client/test_p4_sec_f16_profiles.py::test_banned_or_unlisted_components_are_denied":
        TRACE_THREAD,
    "tests/unit/acs_client/test_p4_sec_f16_profiles.py::test_every_step_and_decision_is_traced_without_content":
        TRACE_THREAD,
    "tests/unit/acs_client/test_p4_sec_f16_profiles.py::test_model_text_cant_author_its_own_provenance":
        TRACE_THREAD,
    "tests/unit/acs_client/test_p4_sec_f16_profiles.py::test_the_decision_record_carries_no_content_or_secret":
        TRACE_THREAD,
    "tests/unit/acs_client/test_p4_sec_f16_profiles.py::test_the_guard_refuses_an_unclassified_operation_before_sending":
        WORKER_PATH,
    "tests/unit/acs_client/test_p4_sec_f16_profiles.py::test_the_guardian_refuses_a_payload_without_provenance":
        TRACE_THREAD,
    "tests/unit/acs_client/test_p4_sec_f16_profiles.py::test_the_guardian_serialises_the_agbom_to_cyclonedx":
        TRACE_THREAD,
    "tests/unit/acs_client/test_p4_sec_f16_profiles.py::test_the_worker_prompt_carries_no_hook_data":
        WORKER_PATH,
    "tests/unit/acs_client/test_p4_sec_f16_t07_decisions.py::test_a_defer_from_the_guardian_ends_in_a_denial":
        TRACE_THREAD,
    "tests/unit/acs_client/test_p4_sec_f16_t07_decisions.py::test_an_ask_is_refused_by_a_client_with_no_approver":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_d1b_configuration.py::test_decisions_and_trace_events_name_the_bundles_policy":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_d1b_configuration.py::test_scene_1_a_document_cant_choose_the_recipient":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_d1b_configuration.py::test_the_rules_read_the_bundles_control_arguments":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_d1d_review_r21_r25.py::test_a_chain_of_links_through_links_is_refused_quickly":
        FILE_MODES,
    "tests/unit/acs_guardian/test_d1d_review_r21_r25.py::test_a_trace_symlink_repointed_into_a_forbidden_directory_writes_nothing":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_d1d_review_r21_r25.py::test_the_trace_is_checked_again_before_each_write":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_http.py::test_the_real_client_works_through_the_adapter":
        HTTP,
    "tests/unit/acs_guardian/test_p4_sec_f16_http.py::test_http_level_refusals_carry_no_json_rpc_body":
        HTTP,
    "tests/unit/acs_guardian/test_p4_sec_f16_http.py::test_an_oversized_or_unlengthed_body_is_refused":
        HTTP,
    "tests/unit/acs_guardian/test_p4_sec_f16_http.py::test_json_rpc_errors_are_200_and_batches_are_refused":
        HTTP,
    "tests/unit/acs_guardian/test_p4_sec_f16_http.py::test_the_rate_limit_refuses_with_429":
        HTTP,
    "tests/unit/acs_guardian/test_p4_sec_f16_http.py::test_the_guardian_process_starts_on_loopback_and_refuses_otherwise":
        HTTP,
    "tests/unit/acs_guardian/test_p4_sec_f16_t03_integrity.py::test_concurrent_copies_of_one_request_are_admitted_once":
        THREADS,
    "tests/unit/acs_guardian/test_p4_sec_f16_t04_chain.py::test_a_failed_chain_write_is_an_error_never_an_unchained_allow":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t04_chain.py::test_a_request_for_another_tenant_in_the_session_is_refused":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t04_chain.py::test_a_restart_terminates_live_sessions":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t04_chain.py::test_a_wrong_client_head_is_chain_mismatch":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t04_chain.py::test_a_wrong_final_chain_hash_is_denied_and_recorded":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t04_chain.py::test_an_answer_that_publishes_no_new_head_is_refused":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t04_chain.py::test_an_ended_session_cant_be_reopened":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t04_chain.py::test_audit_profile_fields_are_on_every_entry":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t04_chain.py::test_every_content_bearing_step_is_chained_and_its_head_published":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t04_chain.py::test_session_end_seals_the_chain_and_the_session":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t04_chain.py::test_the_published_head_is_inside_the_signed_response":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t04_chain.py::test_the_store_is_append_only_and_tenant_partitioned":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t04_chain.py::test_verify_chain_detects_a_rewritten_store":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_a_banned_tool_is_denied":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_a_second_session_start_is_refused":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_a_tool_request_outside_intent_is_denied_with_no_approver":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_a_write_outside_intent_is_denied":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_an_anonymous_session_cant_claim_an_identity":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_content_needs_the_snapshot_first_and_turn_ids_must_match":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_decisions_carry_evaluator_and_policy_references":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_forged_channel_origins_are_denied":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_inconsistent_and_dangling_lineage_are_denied":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_ingestion_needs_an_allowed_request_in_the_turn":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_no_step_before_session_start":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_secret_shaped_text_in_an_answer_is_redacted":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_session_start_binds_identity_and_scopes_intent":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_the_guardian_never_returns_ask":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_untrusted_data_cant_steer_a_tool":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t05_policy.py::test_untrusted_data_into_user_memory_is_deferred_then_bounded":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t12_keys.py::test_a_client_holding_a_retired_key_cant_start_a_session":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t12_keys.py::test_a_session_is_pinned_and_new_sessions_use_the_active_key":
        TRACE_THREAD,
    "tests/unit/acs_guardian/test_p4_sec_f16_t12_keys.py::test_revocation_ends_the_sessions_using_the_key":
        TRACE_THREAD,
    "tests/unit/shared/test_m24_fit_estimate.py::test_reservation_rule_has_one_implementation":
        FIT_RESERVATION,
    "tests/unit/demo_page/test_d4b_page_and_build.py::test_a_dirty_tree_is_refused_untracked_files_included":
        GIT,
    "tests/unit/demo_page/test_d4b_page_and_build.py::test_only_the_listed_paths_reach_the_site":
        GIT,
    "tests/unit/demo_page/test_d4d_runtime_and_notices.py::test_the_pages_workflow_runs_only_by_hand_with_every_action_pinned":
        WORKFLOW,
    "tests/unit/demo_page/test_d5a_pyodide_ci.py::test_prepare_unpacks_the_core_and_every_checked_wheel":
        TOOLS,
    "tests/unit/demo_page/test_d5a_pyodide_ci.py::test_prepare_writes_nothing_unless_every_file_matches":
        TOOLS,
    "tests/unit/demo_page/test_d5a_pyodide_ci.py::test_prepare_writes_the_bytes_it_checked_not_the_files_again":
        TOOLS,
    "tests/unit/demo_page/test_d5a_pyodide_ci.py::test_prepare_wants_a_new_folder_outside_the_repository":
        TOOLS,
    "tests/unit/demo_page/test_d5a_pyodide_ci.py::test_check_passes_only_a_clean_run":
        TOOLS,
    "tests/unit/demo_page/test_d5a_pyodide_ci.py::test_ci_runs_the_pyodide_set_with_every_action_pinned":
        CI,
    "tests/unit/demo_page/test_d5b_local_run_and_package.py::test_the_server_listens_on_127_0_0_1_only_with_those_types":
        SOCKET,
    "tests/unit/demo_page/test_d5b_local_run_and_package.py::test_a_port_in_use_is_refused_not_shared":
        LISTEN,
    "tests/unit/demo_page/test_d5b_local_run_and_package.py::test_ci_builds_the_package_from_the_pinned_tools":
        CI,
    "tests/unit/demo_page/test_d5b_local_run_and_package.py::test_the_dev_container_image_is_pinned_by_digest":
        DEVCONTAINER,
    "tests/unit/demo_page/test_d5b_local_run_and_package.py::test_the_package_check_passes_only_the_expected_build":
        PACKAGE_TOOL,
    "tests/unit/demo_page/test_d5b_local_run_and_package.py::test_the_package_check_wants_one_sdist_and_one_wheel":
        PACKAGE_TOOL,
    "tests/unit/demo_page/test_d5c_readme.py::test_every_repository_path_the_readme_names_exists":
        README_PATHS,
    "tests/unit/demo_page/test_d5c_readme.py::test_the_screenshot_is_a_small_png":
        README_PATHS,
    "tests/unit/demo_page/test_d6b_writeup.py::test_the_write_up_has_its_nine_sections_limits_first":
        WRITE_UP,
    "tests/unit/demo_page/test_d6b_writeup.py::test_the_write_ups_numbers_are_the_pinned_answers":
        WRITE_UP,
    "tests/unit/demo_page/test_d6b_writeup.py::test_every_table_row_is_the_scenario_files_row":
        WRITE_UP,
    "tests/unit/demo_page/test_d6b_writeup.py::test_the_attacks_number_never_stands_alone_and_the_conditions_are_stated":
        WRITE_UP,
    "tests/unit/demo_page/test_d6b_writeup.py::test_the_write_up_makes_none_of_the_avoided_claims":
        WRITE_UP,
    "tests/unit/demo_page/test_d6b_writeup.py::test_the_write_up_cites_no_id_the_glossary_doesnt_cover":
        WRITE_UP,
    "tests/unit/demo_page/test_d6b_writeup.py::test_every_path_and_link_the_write_up_names_exists":
        WRITE_UP,
}


def skip_reason(nodeid: str):
    return SKIP.get(nodeid) or SKIP.get(nodeid.split("[")[0])


def stale_entries():
    """Keys whose file doesn't exist or doesn't define the named test (or class),
    and ignored files that don't exist. Checked against the source, not against
    what was collected, so a run of one test or a `-k` selection is checked like the
    whole set. A parametrised key is checked by its test's name; that its case id
    still exists isn't checked."""
    tests = Path(__file__).parent
    defined = {}
    stale = []
    for key in SKIP:
        path, *names = key.split("::")
        if path not in defined:
            file = tests.parent / path
            defined[path] = _defined_names(file) if file.is_file() else set()
        if not names or any(n.split("[")[0] not in defined[path] for n in names):
            stale.append(key)
    return sorted(stale) + sorted(p for p in COLLECT_IGNORE if not (tests / p).is_file())


def _defined_names(file):
    tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    return {node.name for node in ast.walk(tree) if isinstance(node, kinds)}
