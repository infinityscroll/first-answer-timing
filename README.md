# The same answer can appear earlier or later depending on what happens next

On October 18, [Jitendra Prajapati, writing as infinityscroll](https://github.com/microsoft/lost_in_conversation/issues/9), raised a concrete concern about measuring first-answer timing against final conversation length. If a correct answer ends a test, that denominator can reveal the outcome. This study tests the hypothesis in that issue on a separate public dataset. Codex developed the analysis and implementation at Prajapati’s request.

**A direct example.** In [run 58](https://github.com/ascender1729/interpercentile-decomposition-audit/blob/c2d8a88347c0d55f28db21da549c4aa3229a427a/repo/logs_run1_frozen/actions/sharded/sharded_actions_llama3.3-70b.jsonl#L58) and [run 103](https://github.com/ascender1729/interpercentile-decomposition-audit/blob/c2d8a88347c0d55f28db21da549c4aa3229a427a/repo/logs_run1_frozen/actions/sharded/sharded_actions_llama3.3-70b.jsonl#L103), all system, user and assistant text through the first answer is identical. The model tried on turn 1 with one of six information fragments revealed and got the answer wrong both times. Run 58 failed after six turns. Run 103 succeeded on turn 4. Dividing by realized length puts the first answer at **16.7% versus 25%**, in different bins. The first answer itself never changed.

## Reproduce the mechanism

Run `python3 demo.py` for a dependency-free illustration with two synthetic traces that share their first answer. One conversation stops after one turn and one after four. Dividing the same first turn by the eventual length yields 100% and 25%. The [prefix-only metric](timing.py) reports one of six fragments seen in both cases. The example isolates the effect of changing the end time. The archived study below uses real traces.

## What was tested

[Laban et al., ICLR 2026, §3.2](https://proceedings.iclr.cc/paper_files/paper/2026/file/59f6421e64707225fdf5b28840679a07-Paper-Conference.pdf#page=4) describe the stopping rule. Their [Table 3 and Appendix F.1](https://proceedings.iclr.cc/paper_files/paper/2026/file/59f6421e64707225fdf5b28840679a07-Paper-Conference.pdf#page=22) compare performance by first-attempt timing for math and code. The authors' precise denominator and bin implementation remain unverified. No original Table 3 data are analyzed here.

[Pavan Kumar Dubasi's October 3 release](https://github.com/ascender1729/interpercentile-decomposition-audit/tree/c2d8a88347c0d55f28db21da549c4aa3229a427a) contains different model runs and [pins the same simulator revision](https://github.com/ascender1729/interpercentile-decomposition-audit/blob/c2d8a88347c0d55f28db21da549c4aa3229a427a/scripts/setup_harness.sh#L5-L13) identified in the GitHub question. Its release predates the question. The [simulator](https://github.com/microsoft/lost_in_conversation/blob/c865793fe34a929d316119b0451d01bd9183bcfd/simulator_sharded.py#L42-L110) tracks distinct information fragments, called shards, records each classified answer, and stops on success. The independent corpus is evidence about the mechanism. No external adoption of this audit or acknowledgment of the GitHub question was verified.

## Primary test on sharded math

Let F denote the one-based assistant turn of the first answer and L the final turn. Let K be the number of distinct shard IDs seen at that answer and S the original number of shards. F/L becomes available when the conversation ends. K/S and F are already known when the first answer is classified.

Of 1,802 runs across nine model labels, 1,656 had binary scores and 146 had no score. Among the 1,251 scored runs with K < S, the check F/L = 1 identified all 249 correct first attempts with zero false positives among 1,002 incorrect attempts. This follows from the stopping rule for runs with information still available. Final success after retries was higher, at 748/1,251. The same test on F < S correctly classified 1,219/1,219. Across all scored runs there were 96 false positives because an incorrect answer can end the test when the information is exhausted.

| Fraction used for timing | 0–20% | 20–40% | 40–60% | 60–80% | 80–100% |
|---|---:|---:|---:|---:|---:|
| F/L | 8/27 | 59/165 | 168/309 | 227/391 | 595/764 |
| K/S | 13/28 | 114/211 | 228/368 | 346/520 | 356/529 |
| F/S capped at 1 | 13/28 | 109/197 | 222/352 | 340/495 | 373/584 |

Entries count **final successes / scored runs**, pooled without reweighting, with upper endpoints included. The last-minus-first difference falls from 48.25 percentage points under F/L to 20.87 under K/S. The first bins are small and the two metrics describe different quantities. The result does not show a causal benefit or penalty for trying earlier. The model-specific and opposite endpoint conventions are in [results.json](results.json).

Matching the same model, problem, first-answer turn and ordered sequence of revealed shard IDs produced 438 pairs with opposite final outcomes in 115 groups. F/L placed the successful conversation later in 143 pairs, earlier in 5, and at the same point in 290. Using the five bins gives 109 later, 2 earlier and 327 ties. K/S and F/S are equal by design within these pairs. Runs can occur in multiple pairs. No independence or significance tests are assumed.

## Checks and exploratory analysis

* One math log, llama4-maverick line 257, reports shard 8 on a seven-shard task. The primary study uses the simulator's distinct-count rule. Excluding this run gives the same 438 matched pairs and the same perfect separation on the remaining 1,250 incomplete runs.
* In a separate exploratory actions task, 993 of 1,057 sharded runs had a final score. Twenty had no score on the first attempt. The strongest matching control requires identical assistant, system and user models and all non-log text through and including the first answer. For 117 opposite-outcome pairs from 34 groups, 24 had different F/L values. In all 24 the successful run appeared later. Eleven crossed a right-closed bin boundary. No opposite-outcome math pair met this exact-text criterion. These checks were added after inspecting the primary data. [Details](sensitivity.json)
* [check.py](check.py) independently reconstructed timing from evaluation events, checked final scores against the last evaluation, verified both bin conventions, and reproduced the ordered-prefix pair counts. [test_prefix.py](test_prefix.py) failed the test on any read past the first answer classification. All 2,649 scored runs passed.

## Use and reproduce

The zero-dependency [prefix_progress](timing.py) function reports first turn and revealed fraction without looking ahead. Use a fixed known count of planned shards for each task. This change prevents future turns from entering the timing variable. The choice of what to ask, which shards appear first, and problem difficulty can still affect the observed association.

```python
from timing import prefix_progress
position = prefix_progress(row["trace"], len(task["shards"]))
```

Use Python 3.10 or later. For a fresh copy, download the pinned archive without extracting or executing its contents. study.py checks its SHA-256 before parsing. The source logs are excluded from the analysis package. See the [upstream data credits and conditions](https://github.com/ascender1729/interpercentile-decomposition-audit/blob/c2d8a88347c0d55f28db21da549c4aa3229a427a/README.md#licence). The source logs predate the question. They test the statistical mechanism. The original Table 3 calculation remains unknown.

```sh
curl -fsSL https://codeload.github.com/ascender1729/interpercentile-decomposition-audit/tar.gz/c2d8a88347c0d55f28db21da549c4aa3229a427a -o corpus.tar.gz
python3 -B study.py
python3 -B check.py
python3 -B sensitivity.py
python3 -B test_prefix.py
shasum -a 256 -c outputs.sha256
```
