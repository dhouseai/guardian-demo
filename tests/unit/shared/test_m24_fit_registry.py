# component: m24_test_suite
# role: fit_registry_verification
# consumes: guardian/shared/model_fit/fit_registry.py, guardian/shared/model_fit/gpu_probe.py
# produces: pytest_m24_sub5_bug1_sub3_results
# db_role: none

"""HERA-024-SUB-5-BUG-1-SUB-3: the per-machine fit registry."""

import json
import threading
from dataclasses import replace

import pytest

from guardian.shared.model_fit.fit_registry import (
    DOES_NOT_FIT,
    ESTIMATED,
    FITS,
    MEASURED,
    FitKey,
    FitRecord,
    FitRegistry,
    ModelDoesNotFit,
    default_machine_id,
)
from guardian.shared.model_fit.gpu_probe import FakeProbe

SHA = "25b653915ea21da7a0983b3804be167b7e205646b87af8a3daa1d8bf2de46111"  # the teacher Q4_K_S


def key(**changes) -> FitKey:
    device = FakeProbe.single().devices()[0]
    base = FitKey.for_device(SHA, 8192, "q8_0", "gen", device, "llama-server", "b11228")
    return replace(base, **changes)


def registry(tmp_path) -> FitRegistry:
    return FitRegistry(tmp_path, machine_id="laptop")


def test_a_measured_fit_gives_its_reservation(tmp_path):
    reg = registry(tmp_path)
    stored = reg.put(FitRecord.fits(key(), 9177, budget_mb=10600, model_key="qwen3-14b@q4_k_s"))
    assert stored.reservation_mb == 9700 and stored.recorded_at  # the SUB-5 rule
    assert reg.reservation_mb(key()) == 9700
    assert reg.get(key()) == stored
    assert (tmp_path / "laptop" / f"{key().id}.json").is_file()


def test_no_result_is_none(tmp_path):
    assert registry(tmp_path).reservation_mb(key()) is None


def test_a_failing_result_refuses_with_its_suggestion(tmp_path):
    reg = registry(tmp_path)
    reg.put(FitRecord.does_not_fit(key(), 10000, ESTIMATED, suggestion="Qwen3-14B-UD-Q3_K_XL"))
    with pytest.raises(ModelDoesNotFit, match="try Qwen3-14B-UD-Q3_K_XL") as refused:
        reg.reservation_mb(key())
    assert refused.value.record.verdict == DOES_NOT_FIT


@pytest.mark.parametrize(
    "change",
    [
        {"driver_version": "620.01"},
        {"runtime_version": "b12000"},
        {"gpu_uuid": "GPU-other"},
        {"gpu_name": "Other GPU"},
    ],
)
def test_any_machine_change_leaves_the_old_result_unused_but_listed_as_stale(tmp_path, change):
    reg = registry(tmp_path)
    reg.put(FitRecord.fits(key(), 9177, budget_mb=10600))
    now = key(**change)
    assert reg.reservation_mb(now) is None
    assert [r.key for r in reg.stale(now)] == [key()]
    assert reg.stale(key(context_length=4096, **change)) == []  # another configuration


def test_a_measurement_is_never_replaced_by_an_estimate(tmp_path):
    reg = registry(tmp_path)
    reg.put(FitRecord.fits(key(), 9177, budget_mb=10600))
    kept = reg.put(FitRecord.fits(key(), 9450, budget_mb=10600, fit_mode=ESTIMATED))
    assert kept.fit_mode == MEASURED and reg.reservation_mb(key()) == 9700
    reg.put(FitRecord.fits(key(), 9000, budget_mb=10600))  # a new measurement does replace it
    assert reg.reservation_mb(key()) == 9500


@pytest.mark.parametrize(
    "build",
    [
        lambda: FitRecord(key(), FITS, MEASURED, 10600, 9177, 9600),  # not the x1.05 rule
        lambda: FitRecord.fits(key(), 9900, budget_mb=10000),  # reservation over the budget
        lambda: FitRecord(key(), FITS, MEASURED, 10600, None, None),
        lambda: FitRecord(key(), "maybe", MEASURED, 10600),
        lambda: key(gguf_sha256="ABC"),
        lambda: key(kv_cache_type="q7"),
        lambda: key(mode="train"),
        lambda: key(context_length=True),
        lambda: key(driver_version=""),
    ],
)
def test_invalid_records_and_keys_raise(build):
    with pytest.raises(ValueError):
        build()


def test_damaged_or_foreign_files_count_as_no_result(tmp_path):
    reg = registry(tmp_path)
    reg.put(FitRecord.fits(key(), 9177, budget_mb=10600))
    path = tmp_path / "laptop" / f"{key().id}.json"
    path.write_text("{not json", encoding="utf-8")
    assert reg.get(key()) is None and reg.records() == []
    other = FitRecord.fits(key(context_length=4096), 8000, budget_mb=10600).to_dict()
    path.write_text(json.dumps(other), encoding="utf-8")  # a file under the wrong name
    assert reg.get(key()) is None


def test_machines_are_kept_apart(tmp_path):
    FitRegistry(tmp_path, "laptop").put(FitRecord.fits(key(), 9177, budget_mb=10600))
    assert FitRegistry(tmp_path, "server").reservation_mb(key()) is None
    assert default_machine_id() and "/" not in default_machine_id()


def test_concurrent_writers_leave_one_valid_result(tmp_path):
    reg = registry(tmp_path)
    start = threading.Barrier(8)

    def write(n):
        start.wait()
        reg.put(FitRecord.fits(key(), 9000 + n, budget_mb=10600))

    threads = [threading.Thread(target=write, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(reg.records()) == 1 and reg.get(key()).measured_mb in range(9000, 9008)
    assert not list((tmp_path / "laptop").glob("*.tmp"))
