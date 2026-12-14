"""Measure first-answer timing in a Microsoft lost_in_conversation sharded log."""

from fractions import Fraction


def timing(row, shard_count):
    """No text or model calls required. The prefix metric is available by first answer."""
    if row["score"] is None:
        return None
    if row["conv_type"] != "sharded" or shard_count < 1 or row["score"] not in (0, 1):
        raise ValueError("Expected scored binary SHARDED data.")
    turns = 0
    prefix = []
    attempts = []
    evaluations = []
    for item in row["trace"]:
        if item["role"] == "assistant":
            turns += 1
        if item["role"] != "log":
            continue
        d = item["content"]
        if d["type"] == "shard_revealed":
            prefix.append(d["shard_id"])
        elif (
            d["type"] == "system-verification"
            and d["response"]["response_type"] == "answer_attempt"
        ):
            attempts.append((turns, tuple(prefix)))
        elif d["type"] == "answer-evaluation":
            evaluations.append(
                (turns, bool(d["score"]) if d["score"] is not None else None)
            )
    if [v[0] for v in attempts] != [v[0] for v in evaluations] or not attempts:
        raise ValueError("Classifier/evaluation mismatch or missing answer.")
    first, order = attempts[0]
    k = len(set(order))
    if not 1 <= k <= shard_count or not 1 <= first <= turns:
        raise ValueError("Invalid timing fields.")
    return {
        "model": row["assistant_model"],
        "problem": row["task_id"],
        "F": first,
        "L": turns,
        "K": k,
        "S": shard_count,
        "prefix": order,
        "first_success": evaluations[0][1],
        "final_success": int(row["score"]),
        "observed": Fraction(first, turns),
        "revealed": Fraction(k, shard_count),
        "planned": min(Fraction(first, shard_count), Fraction(1)),
    }


def prefix_progress(trace, shard_count):
    """Return timing at the first attempt. Never reads any subsequent event or score.

    Return None until a first answer is classified. The caller supplies a fixed, known
    positive count of planned shards. This works with a stream of trace events.
    """
    if type(shard_count) is not int or shard_count <= 0:
        raise ValueError("Expected a known, positive number of shards.")
    turns = 0
    shards = set()
    for item in trace:
        if item["role"] == "assistant":
            turns += 1
        if item["role"] != "log":
            continue
        record = item["content"]
        if record["type"] == "shard_revealed":
            shards.add(record["shard_id"])
        elif (
            record["type"] == "system-verification"
            and record["response"]["response_type"] == "answer_attempt"
        ):
            if turns < 1 or not 1 <= len(shards) <= shard_count:
                raise ValueError("Invalid reveal or assistant-turn counts.")
            return {
                "first_turn": turns,
                "seen": len(shards),
                "planned": shard_count,
                "revealed_fraction": Fraction(len(shards), shard_count),
            }
    return None
