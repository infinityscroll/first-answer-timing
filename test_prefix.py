"""Truncate each log at first classification and fail on any subsequent read."""

import json
import tarfile

from timing import prefix_progress


def prefix(trace):
    for item in trace:
        yield item
        if (
            item["role"] == "log"
            and item["content"]["type"] == "system-verification"
            and item["content"]["response"]["response_type"] == "answer_attempt"
        ):
            raise AssertionError("Read past the first answer classification")


def check():
    tested = 0
    with tarfile.open("corpus.tar.gz") as f:
        for task in ("math", "actions"):
            samples = json.load(
                f.extractfile(
                    next(
                        p
                        for p in f.getnames()
                        if "/harness_overlay/data/sharded_" + task in p
                    )
                )
            )
            planned = {x["task_id"]: len(x["shards"]) for x in samples}
            for path in f.getnames():
                if (
                    f"repo/logs_run1_frozen/{task}/sharded/" not in path
                    or not path.endswith(".jsonl")
                ):
                    continue
                for line in f.extractfile(path):
                    row = json.loads(line)
                    if row["score"] is None:
                        continue
                    trace = row["trace"]
                    r = prefix_progress(prefix(trace), planned[row["task_id"]])
                    index = next(
                        i
                        for i, x in enumerate(trace)
                        if x["role"] == "log"
                        and x["content"]["type"] == "answer-evaluation"
                    )
                    assert r["first_turn"] == sum(
                        x["role"] == "assistant" for x in trace[:index]
                    )
                    actual = len(
                        {
                            x["content"]["shard_id"]
                            for x in trace[:index]
                            if x["role"] == "log"
                            and x["content"]["type"] == "shard_revealed"
                        }
                    )
                    assert (
                        actual == r["seen"]
                        and r["revealed_fraction"] * r["planned"] == actual
                    )
                    tested += 1
    assert tested == 2649 and prefix_progress([], 1) is None
    return tested


if __name__ == "__main__":
    print("Passed", check(), "prefix-only checks")
