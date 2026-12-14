"""Post hoc checks for strict identity of the conversation through the first answer."""

import json
import tarfile
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from study import DATA, bucket, report, timing


def run():
    output = {}
    with tarfile.open(DATA) as f:
        for task in ("math", "actions"):
            data = json.load(
                f.extractfile(
                    next(
                        p
                        for p in f.getnames()
                        if "/harness_overlay/data/sharded_" + task in p
                    )
                )
            )
            tasks = {x["task_id"]: {y["shard_id"] for y in x["shards"]} for x in data}
            groups = defaultdict(lambda: [[], []])
            seen = set()
            omitted = []
            clean = []
            for path in sorted(f.getnames()):
                if (
                    f"repo/logs_run1_frozen/{task}/sharded/" not in path
                    or not path.endswith(".jsonl")
                ):
                    continue
                for i, line in enumerate(f.extractfile(path), 1):
                    r = json.loads(line)
                    if r["score"] is None:
                        continue
                    assert r["conv_id"] not in seen
                    seen.add(r["conv_id"])
                    v = timing(r, len(tasks[r["task_id"]]))
                    seq = {
                        x["content"]["shard_id"]
                        for x in r["trace"]
                        if x["role"] == "log"
                        and x["content"]["type"] == "shard_revealed"
                    }
                    if not seq <= tasks[r["task_id"]]:
                        omitted.append((path.split("/")[-1], i))
                        continue
                    clean.append(v)
                    idx = [
                        a for a, b in enumerate(r["trace"]) if b["role"] == "assistant"
                    ][v["F"] - 1]
                    text = tuple(
                        (x["role"], x["content"])
                        for x in r["trace"][: idx + 1]
                        if x["role"] != "log"
                    )
                    key = (
                        r["task_id"],
                        r["assistant_model"],
                        r["system_model"],
                        r["user_model"],
                        v["prefix"],
                        text,
                    )
                    groups[key][v["final_success"]].append((path.split("/")[-1], i, v))
            count = Counter()
            examples = []
            for losses, wins in groups.values():
                if not losses or not wins:
                    continue
                count["groups"] += 1
                count["rows"] += len(losses) + len(wins)
                for a, b in product(wins, losses):
                    for key in ("F", "K", "S", "revealed", "planned"):
                        assert a[2][key] == b[2][key]
                    count["pairs"] += 1
                    x, y = a[2]["observed"], b[2]["observed"]
                    for key, l, r in (
                        ("fraction", x, y),
                        ("right", bucket(x, True), bucket(y, True)),
                        ("left", bucket(x, False), bucket(y, False)),
                    ):
                        count[
                            key
                            + (
                                "_winner_later"
                                if l > r
                                else "_winner_earlier"
                                if l < r
                                else "_same"
                            )
                        ] += 1
                    if bucket(x, True) != bucket(y, True):
                        examples.append(
                            [
                                {
                                    "file": fname,
                                    "line": i,
                                    "F": v["F"],
                                    "L": v["L"],
                                    "K": v["K"],
                                    "S": v["S"],
                                    "first_success": v["first_success"],
                                    "final_success": v["final_success"],
                                }
                                for fname, i, v in (a, b)
                            ]
                        )
            output[task] = {
                "unique_scored_conversations": len(seen),
                "out_of_range": omitted,
                "valid_only": report(clean),
                "same_text_including_first_answer": dict(count),
                "moved_bins": examples,
            }
            print(task, len(seen), omitted, count, examples[:1])
    Path("sensitivity.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    run()
