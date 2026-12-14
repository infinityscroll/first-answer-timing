"""Synthetic illustration of a changing denominator on a fixed answer prefix."""
from fractions import Fraction
from timing import prefix_progress

start = [
    {"role": "log", "content": {"type": "shard_revealed", "shard_id": 0}},
    {"role": "assistant", "content": "My first answer."},
    {"role": "log", "content": {"type": "system-verification",
                                "response": {"response_type": "answer_attempt"}}},
]
later = [{"role": "assistant", "content": "Another response."} for _ in range(3)]
for trace in [start, start + later]:
    progress = prefix_progress(trace, 6)
    length = sum(x["role"] == "assistant" for x in trace)
    assert progress["revealed_fraction"] == Fraction(1, 6)
    print("Final turn", length, "first / final", Fraction(progress["first_turn"], length),
          "revealed / planned", progress["revealed_fraction"])
