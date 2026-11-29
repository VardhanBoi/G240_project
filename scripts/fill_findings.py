"""Fills reports/findings.yaml from the JSON reports, KEEPING your comments and layout.
Run it after every stage; it fills only the sections whose reports exist.
   python scripts/fill_findings.py            (reads params.yaml for file names)
Always read the result: the marking tool compares it with your files."""
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fishcatch.config import ROOT, load_params, path_of  # noqa: E402
from fishcatch.utils import read_json  # noqa: E402

FORM = ROOT / "reports" / "findings.yaml"


def fmt(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return '"' + v.replace('"', '\\"') + '"'
    return repr(round(v, 6)) if isinstance(v, float) else str(v)


def fill(text, values):
    """values: {('data_issues','unit_mixup','factor'): 60, ...}. Only `null` entries are replaced."""
    out, stack = [], []
    pat = re.compile(r"^(\s*)(['\"]?)([^:'\"#]+?)\2:(\s*)(null|~)?(\s*(#.*)?)$")
    for line in text.splitlines():
        m = pat.match(line)
        if m:
            indent = len(m.group(1))
            while stack and stack[-1][0] >= indent:
                stack.pop()
            stack.append((indent, m.group(3).strip()))
            path = tuple(k for _, k in stack)
            if m.group(5) and path in values:
                line = f"{m.group(1)}{m.group(2)}{m.group(3)}{m.group(2)}:{m.group(4) or ' '}{fmt(values[path])}{m.group(6)}"
        out.append(line)
    return "\n".join(out) + "\n"


def first(items):
    return items[0] if items else {}


def data_values(rep):
    v, di = {}, ("data_issues",)
    for kind in ("leaking_column", "unit_mixup", "sentinel_value", "duplicate_rows", "stuck_sensor",
                 "target_typos", "spelling_variants"):
        v[di + (kind, "present")] = bool(rep[kind]["present"])
    if rep["leaking_column"]["present"]:
        v[di + ("leaking_column", "column")] = rep["leaking_column"]["columns"][0]
    if rep["unit_mixup"]["present"]:
        it = first(rep["unit_mixup"]["items"])
        f = it["factor"] if it["direction"] == "larger" else 1 / it["factor"]
        v.update({di + ("unit_mixup", "column"): it["column"], di + ("unit_mixup", "group_value"): it["group_value"],
                  di + ("unit_mixup", "factor"): f})
    if rep["sentinel_value"]["present"]:
        it = first(rep["sentinel_value"]["items"])
        v.update({di + ("sentinel_value", k): it[k] for k in ("column", "value", "count")})
        v[di + ("sentinel_value", "value")] = int(it["value"]) if float(it["value"]).is_integer() else it["value"]
    if rep["duplicate_rows"]["present"]:
        v[di + ("duplicate_rows", "count")] = rep["duplicate_rows"]["count"]
    if rep["stuck_sensor"]["present"]:
        it = first(rep["stuck_sensor"]["items"])
        v.update({di + ("stuck_sensor", "column"): it["column"], di + ("stuck_sensor", "start_date"): it["first_date"],
                  di + ("stuck_sensor", "end_date"): it["last_date"]})
    if rep["target_typos"]["present"]:
        v[di + ("target_typos", "count")] = rep["target_typos"]["count"]
    if rep["spelling_variants"]["present"]:
        it = first(rep["spelling_variants"]["items"])
        v.update({di + ("spelling_variants", "column"): it["column"],
                  di + ("spelling_variants", "true_levels"): it["true_levels"]})
    return v


def champion_version(db):
    if not Path(db).exists():
        return None
    con = sqlite3.connect(db)
    try:
        r = con.execute("select version from registered_model_aliases where alias='champion'").fetchone()
        return int(r[0]) if r else None
    except sqlite3.Error:
        return None
    finally:
        con.close()


def main():
    p = load_params()
    values = {}
    f = path_of("findings_json", p)
    if f.exists():
        values.update(data_values(read_json(f)))
    s = path_of("mlflow_summary_json", p)
    if s.exists():
        sm = read_json(s)
        values[("tracking", "experiment_name")] = p["mlflow"]["experiment"]
        values[("tracking", "best_run_id")] = sm["run_id"]
        values[("tracking", "registered_model_name")] = p["mlflow"]["model_name"]
        cv = champion_version(ROOT / "mlflow.db")
        if cv:
            values[("tracking", "champion_version")] = cv
    ps = path_of("psi_json", p)
    if ps.exists():
        j = read_json(ps)
        for c, x in j["psi"].items():
            values[("monitoring", "psi", c)] = x
        values[("monitoring", "most_drifted_feature")] = j["most_drifted_feature"]
    m1 = path_of("monitoring_v1_json", p)
    if m1.exists():
        j = read_json(m1)
        for g, x in j["mae_by_group"].items():
            values[("monitoring", "mae_by_group", g)] = x
        values[("monitoring", "worst_served_group")] = j["worst_served_group"]
    m2 = path_of("monitoring_json", p)
    if m2.exists():
        j = read_json(m2)
        values[("monitoring", "mae_v1_on_check")] = j["mae_v1_on_check"]
        values[("monitoring", "mae_v2_on_check")] = j["mae_v2_on_check"]
        values[("monitoring", "decision")] = j["decision"]
    if not FORM.exists():
        sys.exit(f"Copy findings.yaml from your zip to {FORM} first.")
    FORM.write_text(fill(FORM.read_text(encoding="utf-8"), values), encoding="utf-8")
    print(f"filled {len(values)} entries in {FORM}")


if __name__ == "__main__":
    main()
