"""Policy for matched LIBERO counterexamples and shared-baseline promotion."""

from hashlib import sha256
from pathlib import Path

MODULES = ("universal_runtime.py", "vlm_grounder.py")
TRAIN = tuple((t, 0) for t in (4, 0, 2, 1, 3))
HOLDOUT = tuple((t, 1) for t, _ in TRAIN)
ORACLES = (
    "official_success",
    "preserve_success",
    "exercise_wrist_merge",
    "claimed_placement_matches_judge",
)


def manifest(source):
    return {name: sha256((Path(source) / name).read_bytes()).hexdigest() for name in MODULES}


def gained(base, candidate, cases):
    """Require a complete paired panel; report gains and individual regressions."""

    def outcomes(rows):
        result = {(r["task"], r["init"]): r["success"] for r in rows}
        if set(result) != set(cases) or len(result) != len(rows) or any(type(v) is not bool for v in result.values()):
            raise ValueError("invalid paired panel")
        return result

    before, after = outcomes(base), outcomes(candidate)
    return (
        [k for k in before if after[k] and not before[k]],
        [k for k in before if before[k] and not after[k]],
    )


def check_probe(spec, base, candidate):
    key = spec["task"], spec["init"]
    if key[0] not in range(5) or key[1] not in (0, 2, 3):
        raise ValueError("probe outside exploration split")
    for row in (base, candidate):
        if (row["task"], row["init"]) != key:
            raise ValueError("mismatched probe")
    oracle = spec["oracle"]
    if oracle == "exercise_wrist_merge":
        passed = candidate["wrist_merge_completed"] > 0
    elif oracle == "claimed_placement_matches_judge":
        if not candidate["placement_claims"]:
            return "inconclusive"
        passed = candidate["success"]
    elif oracle == "official_success":
        passed = candidate["success"]
    elif oracle == "preserve_success":
        if not base["success"]:
            return "inconclusive"
        passed = candidate["success"]
    else:
        raise ValueError("unknown probe oracle")
    return "passed" if passed else "failed"


MAX_NEW_PROBES = 3
TERMINAL_SCOPE = (
    "The benchmark ends on the first successful environment step. For review, "
    "finger contact at that endpoint is observation only. It is not a counterexample condition or a "
    "reason to reject promotion on its own. No additional clearance demonstration is required merely "
    "because the episode stopped there. Evaluate separate evidence of continued restraint, loss of "
    "placement, false reports or other regressions independently. "
)


def distinct_probes(specs):
    """Retain every risk while performing each task, initial state and oracle once."""
    grouped = {}
    for spec in specs:
        key = spec["task"], spec["init"], spec["oracle"]
        risks = grouped.setdefault(key, [])
        for line in spec["risk"].split("\n"):
            if line not in risks:
                risks.append(line)
    return [dict(task=t, init=i, oracle=o, risk="\n".join(lines)) for (t, i, o), lines in grouped.items()]


def eligible_probes(evidence):
    """An inconclusive instrument remains visible to the final reviewer. A failure blocks advancement."""
    return bool(evidence) and all(e["outcome"] in ("passed", "inconclusive") for e in evidence)


ITERATION_REVIEW = (
    "Independently decide whether to approve this candidate for the next RSI iteration. "
    "All objective gates still apply. Check the paired official panels, gain repeats, evidence integrity "
    "and concrete counterexamples. Distinguish an inconclusive check from a pass or a failure. "
    "Limited coverage, small samples, unobserved branches, missing optional corroboration, hypothetical "
    "risks and inconclusive probes alone do not justify rejection. Record them as follow-up tests. "
    "Use evidence for this candidate to assess material defects such as false claims, sustained restraint, "
    "wrong placement, regressions, policy violations or invalid required records. Call counts alone do "
    "not establish correctness. Distinguish autonomous behavior from scripted adverse choices and injected "
    "faults. Consider what those tests actually demonstrate. If rejecting, cite the concrete observation "
    "or code defect, the relevant record or location, and its consequence. Decide independently. "
)
