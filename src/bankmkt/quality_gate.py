"""CI quality gate: fail the build if any model metric falls below its agreed threshold.

Thresholds live in `mlops/quality_gates.yaml` so they are versioned and reviewed like code.
    python -m bankmkt.quality_gate            # exit code 1 if any gate fails
"""
from __future__ import annotations

import json
import operator
import sys
from pathlib import Path

import yaml

OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt}


def lookup(d: dict, dotted: str):
    """Resolve 'a.b.c' through nested dicts. Keys may themselves contain dots (e.g. MRR@10)."""
    if dotted in d:
        return d[dotted]
    head, _, rest = dotted.partition(".")
    while head not in d and rest:
        nxt, _, rest = rest.partition(".")
        head = f"{head}.{nxt}"
    return lookup(d[head], rest) if rest else d[head]


def check(config: Path = Path("mlops/quality_gates.yaml")) -> list[dict]:
    gates = yaml.safe_load(config.read_text())["gates"]
    results = []
    for g in gates:
        value = lookup(json.loads(Path(g["file"]).read_text()), g["metric"])
        ok = OPS[g["op"]](value, g["threshold"])
        results.append({**g, "value": value, "passed": bool(ok)})
    return results


def main() -> None:
    results = check()
    width = max(len(r["description"]) for r in results)
    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"[{mark}] {r['description']:<{width}}  {r['value']:.4g} {r['op']} {r['threshold']}")
    failed = [r for r in results if not r["passed"]]
    if failed:
        print(f"\n{len(failed)} quality gate(s) failed: the model must not be promoted.")
        sys.exit(1)
    print("\nAll quality gates passed.")


if __name__ == "__main__":
    main()
