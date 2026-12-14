"""Read the pinned public corpus, never execute external code."""

import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from timing import timing

DATA = Path("corpus.tar.gz")
HASH = "fbc503222aaa63c5f67151cb592ed48fdd10fdf0acba7d9a231f658dbdb0fa0b"


def read():
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == HASH
    tasks = {}
    with tarfile.open(DATA) as f:
        for task, n in [("math", 30), ("actions", 25)]:
            source = next(
                x
                for x in f.getnames()
                if x.endswith(f"/harness_overlay/data/sharded_{task}{n}.json")
            )
            counts = {
                r["task_id"]: len(r["shards"]) for r in json.load(f.extractfile(source))
            }
            assert len(counts) == n
            rows = []
            omitted = 0
            for path in f.getnames():
                if (
                    f"repo/logs_run1_frozen/{task}/sharded/" not in path
                    or not path.endswith(".jsonl")
                ):
                    continue
                for line in f.extractfile(path):
                    r = json.loads(line)
                    assert (
                        r["git_version"] == "c865793fe34a929d316119b0451d01bd9183bcfd"
                    )
                    info = timing(r, counts[r["task_id"]])
                    if info is None:
                        omitted += 1
                        continue
                    assert r["score"] == bool(r["is_correct"])
                    rows.append(info)
            tasks[task] = (rows, omitted)
    return tasks


def bucket(f, right):
    num, den = f.numerator * 5, f.denominator
    return min(4, max(0, (num - int(right)) // den))


def histogram(rows, right):
    out = {}
    for kind in ("observed", "revealed", "planned"):
        total = [0] * 5
        wins = [0] * 5
        for r in rows:
            k = bucket(r[kind], right)
            total[k] += 1
            wins[k] += r["final_success"]
        out[kind] = {
            "n": total,
            "wins": wins,
            "rates": [
                round(w / t, 5) if t else None for w, t in zip(wins, total, strict=True)
            ],
        }
    return out


def stopping(rows):
    return {
        "n": len(rows),
        "unknown_first": sum(r["first_success"] is None for r in rows),
        "first_correct": sum(r["first_success"] is True for r in rows),
        "first_is_last": sum(r["F"] == r["L"] for r in rows),
        "mismatch": sum((r["F"] == r["L"]) != bool(r["first_success"]) for r in rows),
        "final_correct": sum(r["final_success"] for r in rows),
    }


def matched(rows, strict):
    groups = defaultdict(lambda: [[], []])
    for r in rows:
        key = (r["model"], r["problem"], r["F"], r["K"], r["prefix"] if strict else ())
        groups[key][r["final_success"]].append(r)
    counts = Counter()
    for losses, wins in groups.values():
        if not losses or not wins:
            continue
        counts["groups"] += 1
        counts["rows"] += len(losses) + len(wins)
        for a, b in product(wins, losses):
            counts["pairs"] += 1
            assert a["revealed"] == b["revealed"] and a["planned"] == b["planned"]
            for key, func in (
                ("raw", lambda x: x),
                ("right", lambda x: bucket(x, True)),
                ("left", lambda x: bucket(x, False)),
            ):
                x, y = func(a["observed"]), func(b["observed"])
                counts[
                    key
                    + (
                        "_winner_later"
                        if x > y
                        else "_winner_earlier"
                        if x < y
                        else "_same"
                    )
                ] += 1
            if a["first_success"]:
                counts["immediate_win"] += 1
                if a["K"] < a["S"]:
                    counts["immediate_win_incomplete"] += 1
    return dict(counts)


def report(rows):
    return {
        "all": stopping(rows),
        "incomplete": stopping([r for r in rows if r["K"] < r["S"]]),
        "first_before_plan": stopping([r for r in rows if r["F"] < r["S"]]),
        "right": histogram(rows, True),
        "left": histogram(rows, False),
        "matched": matched(rows, False),
        "strict": matched(rows, True),
    }


if __name__ == "__main__":
    output = {}
    for task, (rows, omitted) in read().items():
        d = report(rows)
        print(
            task,
            omitted,
            d["all"],
            d["incomplete"],
            d["first_before_plan"],
            d["right"],
            d["matched"],
            d["strict"],
        )
        output[task] = {
            "unscored": omitted,
            "pooled": d,
            "models": {
                model: report([r for r in rows if r["model"] == model])
                for model in sorted({r["model"] for r in rows})
            },
        }
    Path("results.json").write_text(json.dumps(output, indent=2) + "\n")
