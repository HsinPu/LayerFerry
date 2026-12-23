"""Read-only evidence join for Tiny CPU. This is diagnosis, not a waiver."""

import argparse
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE = runpy.run_path(str(HERE.parent / "phase1.py"))
require = PHASE["require"]
sha = PHASE["sha"]
read = PHASE["read"]
ORDER = (
    ["ple_rows"]
    + [
        f"{i}_{name}"
        for i in range(8)
        for name in (
            "attention_input",
            "selected_rows",
            "attention_output",
            "mlp_input",
            "experts",
            "weights",
            "mlp_output",
            "residual",
        )
    ]
    + ["hidden", "logits"]
)


def first_field(rows):
    return min((r[2] for r in rows), key=ORDER.index)


def swap(event, edge, removed, added):
    require(edge["cutoff"] == edge["first_excluded"] == event["score"], "non-tied cutoff")
    for name, rows in [("added", added), ("removed", removed)]:
        groups = event[name]
        require(len(groups) == 1 and groups[0] in edge["ties"], "not a cutoff group")
        require(list(rows) == list(range(4 * groups[0], 4 * groups[0] + 4)), "unexpected group members")
    require(event["removed"] != event["added"], "no change")


def stress(s):
    require(
        (s["requests"], s["loads"], s["invalid"]) == (3328, 52, 52) and s["within_limits"] is True,
        "incomplete stress",
    )
    for key, cap in [("private_bytes", 32 * 1024 * 1024), ("handles", 4)]:
        samples = s[key]
        require(
            len(samples) == 13
            and all(type(x) is int and x > 0 for x in samples)
            and max(samples) - samples[0] <= cap,
            "resource growth",
        )


def explain(root, evidence, refs):
    import numpy as np

    control = evidence / "control/control.json"
    cache = evidence / "cache/report.json"
    require(
        sha(control) == "28d1b6ae8fbb5e35433fbdd47b4e1acc3428d61a7991ef722723cf76c1c2c59d"
        and sha(cache) == "8f817a37f28793ee2e9afe8c7a0516478fece2a888d4bdd105c9592a5b2a08a6",
        "unqualified tie control",
    )
    probe = read(control)
    checks = read(cache)["checks"]
    require(
        len(checks) == 12
        and all(not c["errors"] for c in checks)
        and sum(c["state"] for c in checks) == 8,
        "cache control failed",
    )
    reports = {m: read(root / "candidate" / (m + "-comparison.json")) for m in ("native", "stable")}
    require(
        reports["stable"]["passed"] == 50 and not reports["stable"]["failures"],
        "stable comparison failed",
    )
    native = reports["native"]
    require(
        native["failed_cases"] == ["length-2052-0.npz", "length-2053-0.npz"], "unexpected failure set"
    )
    for m, report in reports.items():
        require(
            report["reference"] == probe["references"]["fp32-" + m]
            and report["exe"] == sha(PHASE["EXE"]),
            "unrelated comparison",
        )
    results = []
    for n in (2052, 2053):
        label = f"length-{n}-0.npz"
        arrays = {}
        cases = {}
        for mode in ("native", "stable"):
            path = refs / mode / "a" / mode
            require(sha(path / "reference.json") == reports[mode]["reference"], "wrong source")
            cases[mode] = next(c for c in read(path / "reference.json")["cases"] if c["file"] == label)
            require(sha(path / label) == cases[mode]["sha256"], "changed sample")
            with np.load(path / label, allow_pickle=False) as entries:
                arrays[mode] = {
                    side: sorted(int(v) for v in entries[side + "_3_selected_rows"] if v >= 0)
                    for side in "ab"
                }
        require(cases["native"]["prompt"] == cases["stable"]["prompt"], "different inputs")
        for side in "ab":
            errors = [r for r in native["failures"] if r[:2] == [label, side]]
            first = first_field(errors)
            require(first == "3_selected_rows", "earlier divergence")
            sel = next(r for r in errors if r[2] == first)
            i = sel[3]
            a, b = (arrays[mode][side] for mode in ("native", "stable"))
            require(
                a[:i] == b[:i] and [b[i], a[i]] == sel[4:6] and a[i] != b[i],
                "wrong candidate difference",
            )
            removed, added = sorted(set(a) - set(b)), sorted(set(b) - set(a))
            event = next(
                x for x in probe["events"][f"fp32-{n}-{side}"] if x["n"] == n and x["layer"] == 3
            )
            swap(event, cases["native"]["boundary_" + side][0], removed, added)
            results.append(
                {
                    "position": n,
                    "side": side,
                    "first_field": first,
                    "removed": removed,
                    "added": added,
                    "score": event["score"],
                    "fields": [r[2] for r in sorted(errors, key=lambda row: ORDER.index(row[2]))],
                }
            )
    return results


def verdict(code, qualification, admitted):
    require(
        code in (0, 1) and qualification in ("PASS", "FAIL") and type(admitted) is bool,
        "incomplete run",
    )
    if code or qualification == "FAIL":
        return "FAIL"
    return "PASS" if admitted else "BLOCKED"


def stable_link(proof, data, qualification, binary):
    require(
        proof["status"] == data["status"] == "PASS"
        and proof["selector"] == "stable-index-v1"
        and data["aborted"] is False
        and data["injected"] is False
        and data["confirmed"] == data["events"] == 278
        and data["first"] is None,
        "incomplete stable Y03",
    )
    require(
        data["reference"] == proof["reference"]
        and data["qualification"] == qualification
        and data["test_exe"] == binary,
        "Y03 identity mismatch",
    )


STATIONS = (
    "qsa",
    "gdn",
    "hc",
    "norm",
    "moe",
    "ple",
    "head",
    "y03-short",
    "y03-short-native",
    "z06-stable",
)


IDENTITY = {
    "gdn": {
        "reference": "1722a945febd3733adc4d9b67fbcfa3250247794133ec780dfa25e2439fb9086",
        "schema": "gdn-cpu-v1",
    },
    "hc": {
        "reference": "4802c7dd1845018940ee6e54d28e0fd6e106182b4491e9d1b0ed082bf70a40ea",
        "schema": "hc-cpu-v1",
    },
    "head": {
        "reference": "987e9acd7c4c511f5dfe0733bf1a26013e23e4a53792d8c24cabde764a0de962",
        "schema": "head-cpu-v1",
    },
    "moe": {
        "reference": "21648b1fe48f98e5c866c6c89b05626028aa3fe5b7e93fe8d373c6360f3e8e63",
        "schema": "moe-stages-v1",
    },
    "norm": {
        "reference": "85e07ec9b243cb47d10378a4c5a35bd8cea27363f21f6fcfcc1a7741294b53c5",
        "schema": "y07-norm-cpu-v1",
    },
    "ple": {
        "reference": "da2da044134e8947d07ad1e3ff9da338633e76a9e3e12464058ddc2eedbb6c6f",
        "schema": "ple-cpu-v1",
    },
    "qsa": {
        "reference": "06bcbca813b32f5f5ddaf93196719f6a65d7959f470d76db83cc82a7a434cd61",
        "schema": "y07-qsa-cpu-v2",
        "selector": "stable-index-v1",
    },
    "y03-short": {
        "case": "short",
        "reference": "b357850df29d0ec720ff035893afb549b9b99f7eae5f4115dcf0a3a9048b84d0",
        "selector": "stable-index-v1",
    },
    "y03-short-native": {
        "case": "short",
        "reference": "4c6e0b6490e81a30c488df418ae933700e201258d380e9cbb8a35de4ded279ac",
        "selector": "native",
    },
    "z06-stable": {
        "case": "long",
        "reference": "02119429b88f671d1b5d37e55ac98eb0ff90d4dafdfef1a2d61ce0ee5d7e9492",
        "selector": "stable-index-v1",
    },
}


def operators(receipts, quant, binary):
    require(
        set(receipts) == set(STATIONS)
        and all(r["test_exe"] == binary and r["status"] == "PASS" for r in receipts.values()),
        "operator failure or stale binary",
    )
    for name, fields in IDENTITY.items():
        require(all(receipts[name].get(k) == v for k, v in fields.items()), "wrong station: " + name)
    require(quant["test_exe"] == binary, "wrong quant build")
    result = {}
    for mode in ("native", "stable-index-v1"):
        q = quant[mode]
        require(
            q["cases"] == 261
            and q["passed"] == 261 - len(set(q["failed"]))
            and len(q["failed"]) == len(set(q["failed"])),
            "inconsistent Y11",
        )
        result[mode] = {k: q[k] for k in ("cases", "passed", "failed")}
    return result


def reference_root(base, run, details):
    root = Path(run["reference_root"])
    parent = details["parent"]
    require(
        root.is_absolute()
        and root.name == "refs"
        and root.parent.name.startswith("close-")
        and root.parent.parent == base
        and root == Path(parent["path"])
        and run["references"] == parent["pin"]
        and root.is_dir()
        and not root.is_symlink()
        and not root.is_junction()
        and root.resolve().is_relative_to(base.resolve()),
        "wrong reference origin",
    )
    return root


def report(root, evidence, ops, pin):
    path = root / "close.json"
    require(sha(path) == pin, "untrusted summary")
    run = read(path)
    require(
        run["version"] == "0.1.34" and run["driver"] == sha(HERE.parent / "phase1.py"),
        "different driver",
    )
    require(
        run["coordinator"] == sha(PHASE["EXE"].parent / "examples/cpu_close.exe"),
        "different coordinator",
    )
    require(run["candidate"] == sha(root / "candidate/batch.json"), "different candidate")
    refs = reference_root(PHASE["BASE"], run, read(root / "candidate/batch.json")["details"])
    require(
        run["references"] == sha(refs / "batch.json"),
        "different batch",
    )
    code = PHASE["audit"](root / "candidate", run["candidate"], PHASE["identity"]()[0])
    require(code == run["exit"], "unexpected status")
    details = read(root / "candidate/batch.json")["details"]
    require(
        details["comparisons"] == run["comparisons"]
        and details["gate"] == run["gate"]
        and run["references"] == details["parent"]["pin"],
        "mismatched admission",
    )
    stress(run["stress"])
    cause = explain(root, evidence, refs) if code else []
    q = {
        mode: read(evidence / ("qual-" + mode) / "qualification.json") for mode in ("native", "stable")
    }
    failure = q["native"]["first"]
    require(
        q["native"]["selector"] == "native" and q["native"]["case"] == "long",
        "wrong native qualification",
    )
    if q["native"]["status"] == "FAIL":
        require(
            failure["n"] == 2052 and failure["first"]["field"] == "7_selected_rows",
            "changed native Y03",
        )
    else:
        require(failure is None, "inconsistent qualification")
    rust = read(evidence / "y03-stable/report.json")
    stable_link(
        q["stable"],
        rust,
        sha(evidence / "qual-stable/qualification.json"),
        sha(evidence / "verified/lib-test.exe"),
    )
    for name, record in rust["artifacts"].items():
        require(
            Path(name).name == name
            and name not in (".", "..")
            and sha(evidence / "y03-stable" / name) == record["sha256"],
            "damaged Y03 evidence",
        )
    refs = {name: ops / "verified" / name / "report.json" for name in [*STATIONS, "y11"]}
    quant = read(refs["y11"])
    op = operators({name: read(refs[name]) for name in STATIONS}, quant, rust["test_exe"])
    control = read(evidence / "control/control.json")
    for mode, ref in [("native", "q8-native"), ("stable-index-v1", "q8-stable")]:
        require(
            quant[mode]["reference"] == control["references"][ref] and len(quant[mode]["rows"]) == 261,
            "Y11 reference mismatch",
        )
    status = verdict(code, q["native"]["status"], run["gate"]["cuda_ready"])
    if any(x["failed"] for x in op.values()):
        status = "FAIL"
    require(sha(path) == pin, "changed summary")
    return {
        "status": status,
        "cuda_ready": status == "PASS",
        "close_sha256": pin,
        "native_first": cause,
        "y11": op,
        "operator_digests": {k: sha(v) for k, v in refs.items()},
        "y03_native": failure,
        "y03_stable_events": rust["events"],
        "sources": {
            name: sha(evidence / name)
            for name in (
                "control/control.json",
                "cache/report.json",
                "qual-native/qualification.json",
                "qual-stable/qualification.json",
                "y03-stable/report.json",
            )
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("root", "evidence", "ops", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    PHASE["K"]["destination"](args.out, [args.root, args.evidence, args.ops])
    result = report(args.root, args.evidence, args.ops, args.pin)
    PHASE["save"](args.out, result)
    print("CONFIRMED", result["status"], sha(args.out))
    sys.exit({"PASS": 0, "FAIL": 1, "BLOCKED": 3}[result["status"]])
