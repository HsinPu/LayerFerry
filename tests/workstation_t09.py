"""Read-only aggregation of pre-audited attempts. Never grants GPU admission."""

import re
import runpy
from collections import Counter
from pathlib import Path

TARGETS = runpy.run_path(str(Path(__file__).with_name("workstation_matrix.py")))["TARGETS"]


def need(value, reason):
    if not value:
        raise ValueError("T09: " + reason)


def decision(attempts):
    need(bool(attempts), "empty history")
    suite = attempts[0][1]["suite_id"]
    seen = []
    ledger = []
    first = None
    need(re.fullmatch("[a-f0-9]{64}", suite), "identity")
    observed_votes = {k: set() for k in TARGETS}
    blocked = {}
    failed = []
    for number, (seal, r) in enumerate(attempts, 1):
        need(re.fullmatch("[a-f0-9]{64}", seal) and seal not in seen, "duplicate or malformed seal")
        need(r["suite_id"] == suite and type(r["attempt"]) is int and r["attempt"] == number, "attempt")
        need([h["seal"] for h in r["history"]] == seen, "ancestry")
        need(r["t03"] is False and r["release"] is False, "unauthorized admission")
        cells = r["matrix"]
        need(cells.keys() == TARGETS.keys(), "coverage")
        seen.append(seal)
        states = {}
        observations = {}
        for key, target in TARGETS.items():
            row = cells[key]
            verdict = row["status"]
            observed = row["observed"]
            need(row["target"] == target and observed in ("PASS", "BLOCKED", "FAIL"), "case")
            need(verdict == ("BLOCKED" if row["blocked_by"] else observed), "inconsistent dependency")
            if verdict == "BLOCKED":
                need(
                    row["blocked_by"] and all(cells[k]["status"] != "PASS" for k in row["blocked_by"]),
                    "spurious block",
                )
                blocked[key] = sorted(set(blocked.get(key, [])) | set(row["blocked_by"]))
            # A case may have run even when its qualification is blocked.
            if observed in ("PASS", "FAIL"):
                observed_votes[key].add(observed)
            if observed == "FAIL":
                event = {
                    "case": key,
                    "attempt": number,
                    "target": target,
                    "seal": seal,
                    "evidence": row["evidence"],
                }
                if first is None:
                    first = event
                failed.append(event)
            states[key] = verdict
            observations[key] = observed
        need(r["status"] == ("SUBSET_PASS" if set(states.values()) == {"PASS"} else "FAIL"), "summary")
        ledger.append(
            {
                "attempt": number,
                "seal": seal,
                "counts": dict(Counter(states.values())),
                "states": states,
                "observed": observations,
                "location": r["location"],
            }
        )
    flaky = sorted(k for k, v in observed_votes.items() if v == {"PASS", "FAIL"})
    last = attempts[-1][1]
    return {
        "scope": "workstation-cpu-subset",
        "suite_id": suite,
        "attempts": ledger,
        "counts": ledger[-1]["counts"],
        "first_failure": first,
        "failures": failed,
        "blocked": blocked,
        "flaky": flaky,
        "latest_diagnostics": {
            "fp32": last["selectors"],
            "q8": last["y11_long"]["selectors"],
            "y03": {k: v["first"] for k, v in last["references"].items() if not v["eligible_for_y03"]},
            "tails": last["native_tail"]["selectors"],
        },
        "exit": 1 if failed else (3 if blocked else 0),
        "ineligible": ["formal T00-T02 signoff", "T03 per-device qualification", "Y14 joint rerun"],
        "t03": False,
        "release": False,
    }
