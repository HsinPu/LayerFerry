"""Account for each declared workstation case after the individual proof checkers."""

from graphlib import TopologicalSorter

REQUIRED = {
    "T00": "verify bad-source",
    "T01": "p1 y12-native y12-stable y03-native y03-stable y03-short-native y03-short-stable",
    "T02": (
        "native stable rust-y03-native rust-y03-stable rust-y03-short-native rust-y03-short-stable "
        "y06 y07-norm y07-hc y07-rope y07-gdn y07-qsa y07-moe y07-ple y07-head y07-stops "
        "y07-replay view-faults all-rows mapped-execution retention-io native-tail z05 z06 z07 y11-short y11-long"
    ),
}
TARGETS = {key: stage for stage, words in REQUIRED.items() for key in words.split()}


def need(ok, message):
    if not ok:
        raise ValueError("matrix: " + message)


def order(cases):
    graph = {}
    for c in cases:
        key = c["id"]
        need(key not in graph and TARGETS.get(key) == c["target"], "unknown or duplicate " + key)
        deps = c["depends"]
        need(type(deps) is list and len(deps) == len(set(deps)) and set(deps) <= TARGETS.keys(), key)
        need(type(c["required"]) is int and c["required"] == 1, key)
        expected = 2 if key in ("verify", "y12-native", "y12-stable") else 1
        need(type(c["repeat"]) is int and c["repeat"] == expected, "repeat " + key)
        graph[key] = deps
    need(graph.keys() == TARGETS.keys(), "incomplete case set")
    return list(TopologicalSorter(graph).static_order())


def evidence(key):
    if key == "y07-stops":
        return ["y07-stops.json"]
    if key == "y07-replay":
        return [f"y07-replay-{n}.log" for n in (1, 4, 8, 32)]
    if key == "z07":
        return [f"z07-{k}-{i}.log" for k in ("upstream", "formula") for i in (3, 7)]
    if key.startswith("y12-"):
        return [key + ".log", *[f"cold-{key[4:]}-{side}.log" for side in "ab"]]
    return [
        {
            "bad-source": "bad-source.json",
            "view-faults": "view-faults.json",
            "retention-io": "retention-io/exits.json",
        }.get(key, key + ".log")
    ]


def observed(key, result):
    refs = result["references"]
    if key == "verify":
        runs = result["verify"]["runs"]
        need(
            len(runs) == 2 and all(len({r[field] for r in runs}) == 2 for field in ("run", "batch")),
            "verification pair",
        )
        return "PASS"
    if key == "p1":
        return result[key]
    if key == "y06":
        need(result[key]["sources"] == 398 and result[key]["parts"] == 768, "Y06")
        return "PASS"
    if key.startswith("y12-"):
        ref = refs[key[4:]]
        need(ref["cases_per_install"] == 50 and bool(ref["y12"]), key)
        return "PASS"
    if key.startswith("y03-"):
        eligible = refs[key[4:]]["eligible_for_y03"]
        need(type(eligible) is bool, key)
        return "PASS" if eligible else "FAIL"
    if key.startswith("rust-y03-"):
        return refs[key[9:]]["candidate"]
    if key in ("native", "stable", "y11-long"):
        rec = result["y11_long"] if key == "y11-long" else result["selectors"][key]
        need(type(rec["exit"]) is int and rec["exit"] in (0, 1), key)
        return "FAIL" if rec["exit"] else "PASS"
    return result[key.replace("-", "_")]["status"]


def matrix(cases, result):
    indexed = {c["id"]: c for c in cases}
    cells = {}
    for key in order(cases):
        c = indexed[key]
        blocked = [k for k in c["depends"] if cells[k]["status"] != "PASS"]
        raw = observed(key, result)
        names = evidence(key)
        if raw == "BLOCKED":
            need(
                blocked
                and key.startswith("rust-y03-")
                and not any(f in result["files"] for f in names),
                key,
            )
            names = []
        else:
            need(
                raw in ("PASS", "FAIL") and all(f in result["files"] for f in names),
                "missing proof " + key,
            )
        cells[key] = {
            "target": c["target"],
            "variant": c["variant"],
            "repeat": c["repeat"],
            "observed": raw,
            "status": "BLOCKED" if blocked else raw,
            "blocked_by": blocked,
            "evidence": names,
        }
    return cells
