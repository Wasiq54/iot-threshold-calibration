"""Step 9 test (step9_plan.md §1, carry-over D4), written before the fix of src/step7_repro.py:_failed_rules.
step6_check.json stores some rule values as strings ("True"/"False"); bool("False") is True, so a failed rule could be missed."""
import json, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import step7_repro as R

fails = []
def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        fails.append(name)

with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "check.json"
    p.write_text(json.dumps({"must": {"a_str_false": "False", "b_bool_true": True, "c_dict": {"x": "True", "y": "False"},
                                      "d_str_true": "True", "e_bool_false": False, "f_dict_ok": {"x": True, "y": "True"}}}))
    check("string 'False' and dict with 'False' are failed rules", R._failed_rules(p) == ["a_str_false", "c_dict", "e_bool_false"])
    p.write_text(json.dumps({"must": {"g": "maybe"}}))
    try:
        R._failed_rules(p); check("unknown string value raises", False)
    except ValueError:
        check("unknown string value raises", True)
check("real step6_check.json has no failed rule", R._failed_rules(Path(__file__).resolve().parents[1] / "checkpoints" / "step6_check.json") == [])

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
