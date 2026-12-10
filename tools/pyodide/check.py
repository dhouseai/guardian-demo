# component: pyodide_test_harness
# role: pyodide_result_check
# consumes: the JSON file tools/pyodide/run.mjs wrote for run_suite.py
# produces: the counts, and exit 1 unless the run was clean
# db_role: none

"""Pass a Pyodide test run only if it was clean (D-5a, R-72). Standard library only.

    python -I tools/pyodide/check.py RESULT.json

Clean means: no harness error (an unpinned wheel, a package that didn't load, a Python
error, a result that isn't JSON), no fetch at all and no new file in `pyodide/`, and
pytest's own exit code 0 with no failed test or collection error."""

import json
import sys

HARNESS_ERRORS = ("wheelErrors", "loadErrors", "error", "resultError")


def problems(out: dict) -> list:
    found = [f"{key}: {out[key]}" for key in HARNESS_ERRORS if out.get(key)]
    for key in ("fetchLog", "newDistFiles"):
        if out.get(key):
            found.append(f"{key} isn't empty: {out[key]}")
    result = out.get("result")
    if not isinstance(result, dict):
        return found + ["no test result"]
    if result.get("exit") != 0:
        found.append(f"pytest exited {result.get('exit')}")
    if result.get("counts", {}).get("failed"):
        found.append(f"{result['counts']['failed']} tests failed")
    if result.get("errors"):
        found.append(f"errors: {sorted(result['errors'])[:10]}")
    return found


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -I tools/pyodide/check.py RESULT.json", file=sys.stderr)
        return 2
    with open(argv[0], encoding="utf-8") as fh:
        out = json.load(fh)
    result = out.get("result") if isinstance(out.get("result"), dict) else {}
    print(json.dumps({"node": out.get("node"), "pyodide": out.get("pyodide"),
                      "shimmed": out.get("shimmed"), "counts": result.get("counts"),
                      "seconds": result.get("seconds")}))
    found = problems(out)
    for problem in found:
        print(f"PYODIDE RUN FAILED: {problem}", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
