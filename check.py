"""Independent replay via assistant-turn blocks. No imports from the primary analysis."""

import json
import tarfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


def check(task, results):
    keys = defaultdict(list)
    n = Counter()
    bins = Counter()
    with tarfile.open("corpus.tar.gz") as archive:
        files = archive.getnames()
        path = next(p for p in files if "/harness_overlay/data/sharded_" + task in p)
        planned = {
            x["task_id"]: {q["shard_id"] for q in x["shards"]}
            for x in json.load(archive.extractfile(path))
        }
        for path in files:
            if (
                f"repo/logs_run1_frozen/{task}/sharded/" not in path
                or not path.endswith(".jsonl")
            ):
                continue
            for line in archive.extractfile(path):
                r = json.loads(line)
                if r["score"] is None:
                    n["excluded"] += 1
                    continue
                n["scored"] += 1
                history = r["trace"]
                steps = [i for i, x in enumerate(history) if x["role"] == "assistant"]
                log = [
                    (i, x["content"])
                    for i, x in enumerate(history)
                    if x["role"] == "log"
                ]
                attempts = [(i, x) for i, x in log if x["type"] == "answer-evaluation"]
                assert attempts[-1][1]["score"] == r["score"]
                idx, first = attempts[0]
                f = sum(i < idx for i in steps)
                end = len(steps)
                prefix = tuple(
                    x["shard_id"]
                    for i, x in log
                    if x["type"] == "shard_revealed" and i < idx
                )
                full = planned[r["task_id"]]
                if set(prefix) - full:
                    n["out_of_range_prefix"] += 1
                if len(set(prefix)) < len(full) and first["score"] is not None:
                    n["incomplete_scored_first"] += 1
                    n["incomplete_first_correct"] += int(first["score"])
                    assert (end == f) == (first["score"] == 1)
                    if first["score"] == 1 and 5 * len(set(prefix)) <= 4 * len(full):
                        n["immediate_win_outside_last_revealed_bin"] += 1
                for key, a, b in [
                    ("observed", f, end),
                    ("planned", min(f, len(full)), len(full)),
                    ("revealed", len(set(prefix)), len(full)),
                ]:
                    for side in ("right", "left"):
                        index = sum(
                            (a * 5 > v * b if side == "right" else a * 5 >= v * b)
                            for v in range(1, 5)
                        )
                        bins[side, key, index, "n"] += 1
                        bins[side, key, index, "wins"] += int(r["score"])
                # Additional exact-prefix-text sensitivity. Stored only in memory.
                text = tuple(
                    (x["role"], x["content"])
                    for x in history[: steps[f - 1]]
                    if x["role"] != "log"
                )
                keys[r["assistant_model"], r["task_id"], f, prefix].append(
                    (end, int(r["score"]), text, first["score"])
                )
    d = results["pooled"]
    assert n["scored"] == d["all"]["n"] and n["excluded"] == results["unscored"]
    assert (
        n["incomplete_scored_first"]
        == d["incomplete"]["n"] - d["incomplete"]["unknown_first"]
    )
    assert n["incomplete_first_correct"] == d["incomplete"]["first_correct"]
    for side in ("left", "right"):
        for k in ("observed", "planned", "revealed"):
            for outcome in ("n", "wins"):
                assert d[side][k][outcome] == [
                    bins[side, k, i, outcome] for i in range(5)
                ]
    for group in keys.values():
        for a, b in combinations(group, 2):
            if a[1] == b[1]:
                continue
            winner, loser = (a, b) if a[1] else (b, a)
            status = (
                "later"
                if winner[0] < loser[0]
                else "earlier"
                if winner[0] > loser[0]
                else "same"
            )
            n["strict_" + status] += 1
            if a[2] == b[2]:
                n["identical_prior_text_" + status] += 1
    for key in ("later", "earlier", "same"):
        assert n["strict_" + key] == d["strict"].get(
            "raw_" + ("" if key == "same" else "winner_") + key, 0
        )
    return dict(n)


if __name__ == "__main__":
    results = json.loads(Path("results.json").read_text())
    output = {k: check(k, v) for k, v in results.items()}
    print(output)
    Path("replay.json").write_text(json.dumps(output, indent=2) + "\n")
