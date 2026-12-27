---
pretty_name: SHROOM Text Benchmark v1
language:
- en
license: other
license_name: source-specific-terms
license_link: https://huggingface.co/datasets/ruslann00/shroom-text-benchmark-v1#sources-and-terms
size_categories:
- 1K<n<10K
tags:
- rag
- hallucination-detection
- grounding
- sentence-localization
- evaluation
- benchmark
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test.parquet
---

# SHROOM Text Benchmark v1

**Given a question, retrieved context and a generated answer, which sentences contain an unsupported claim?**
This English evaluation combines 1,469 existing answers from three public test sets. The primary metric is **sentence-level micro F1**. A highlight anywhere on the erroneous sentence counts as a hit. Exact span boundaries and error types are optional.

**The Hub dataset is a frozen index.** To get the questions, documents, answers and labels, run the builder below. It downloads the original files from the authors at pinned revisions, reconstructs the test locally and verifies every row. The [source terms](#sources-and-terms) apply to the underlying data. This is an independent evaluation protocol for noncommercial research.

## Test composition

| Source | Answers | Distinct question–context pairs | Answers with errors | Sentences | Sentences with errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| RAGBench TechQA | 314 | 157 | 131 | 2,823 | 918 |
| RAGBench CUAD | 510 | 510 | 38 | 2,458 | 109 |
| TRIVIA+ | 645 | 457 | 224 | 694 | 229 |
| **Total** | **1,469** | **1,124** | **393** | **5,975** | **1,256** |

The remaining 1,076 answers have no marked error. The test includes technical support, contract analysis and reading comprehension. TechQA contains two generated answers per question. CUAD has five questions per contract across 102 contracts. TRIVIA+ contains answers from several generators. No answers were newly generated for this release.

## Build the local test

Use Python 3.10+ and a fresh output directory. Review the [builder](materialize.py) and the [pinned sources](manifest.json) before running. The scorer uses only the Python standard library.

```bash
python -m pip install "pyarrow>=17" "huggingface_hub>=1"
snapshot=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("ruslann00/shroom-text-benchmark-v1", repo_type="dataset", revision="v1.0.0", token=False))')
python "$snapshot/materialize.py" --out ./shroom-data
```

- `shroom-data/inputs.jsonl` contains `id`, `prompt`, `context` and `response`. Feed only the last three fields to your detector. Use the ID for matching predictions only. Some IDs encode the source and generator.
- `shroom-data/test.jsonl` adds `labels` and `meta` for scoring. `meta.gold` is 1 if any sentence is marked. `meta.units` gives all sentence intervals. Each gold label contains `start`, `end`, `text` and a nullable `label`.
- `shroom-data/sources/` caches the three original Parquet files. Rebuild offline with `--offline --source-dir ./shroom-data/sources`.

The SHA-256 of the full UTF-8 test file is `89e8fa0e3b64261e5c4e425a5c02f225d5f6bb976aa0a483ffd9498bbe1c361f`. The builder rejects changed source files, row order, labels or serialization.

## Score a detector

Write one JSON line per answer in any order. Replace the illustrative IDs and offsets below with your predictions. Offsets count Unicode code points in the unmodified response. The start is inclusive and the end exclusive, as in Python's `response[start:end]`. Use an empty list for a clean answer. Include the optional probability `g` of any hallucination for all answers or omit it throughout.

```jsonl
{"id":"example:1","labels":[{"start":10,"end":14}],"g":0.93}
{"id":"example:2","labels":[],"g":0.08}
```

```bash
python "$snapshot/score.py" --verify-v1 --gold ./shroom-data/test.jsonl \
  --predictions ./predictions.jsonl --out ./metrics.json
```

`--verify-v1` checks the exact test file against the release. The [scorer](score.py) rejects missing, duplicate or extra IDs, invalid spans and predictions marked as truncated. Report overall scores and each source separately. All F1 scores pool counts before computing precision and recall.

| Metric | What counts |
| --- | --- |
| **Sentence F1** (`localization.f1`) | A sentence is predicted positive if a highlight touches at least one of its non-whitespace characters. Each sentence counts once. Highlighting multiple sentences can add false positives. |
| Response F1 (`response.f1`) | An answer is flagged when any span is returned. A correctly flagged answer can still have the wrong sentence highlighted. |
| Character F1 (`char.f1`) | Intersection of predicted and gold character positions, including spaces inside the intervals. Overlapping spans are counted once. |
| Gate AUROC (`gate.auroc`) | Ranking by optional `g` against the binary answer label. The scorer never thresholds `g` or changes the submitted spans. |

## Reference runs

Both runs use Gemma 4 12B IT with a BiGRU localization head. The RAGTruth checkpoint was selected at epoch 4. Mixed continued from this checkpoint on RAGTruth QA, RAGognize, TechQA, CUAD and TRIVIA+ training examples. Step 1,009 was selected on development data. Both decoding thresholds (Gate and top-k) were fixed at 0.5. Numbers below are percentages. [Full counts and per-source results](reference_metrics.json) were recomputed from the saved predictions.

| Detector | Sentence F1 | Response F1 | Character F1 | Gate AUROC |
| --- | ---: | ---: | ---: | ---: |
| RAGTruth | 50.05 | 45.73 | 40.88 | 78.81 |
| RAGTruth → Mixed | **71.36** | **67.66** | **73.07** | **89.98** |

Mixed flagged 249 of 393 positive answers and highlighted an erroneous sentence in 247 of them. It also flagged 94 of 1,076 clean answers.

## Index and annotation rules

The Hub viewer and the following optional snippet expose the index only.

```python
from datasets import load_dataset

index = load_dataset("ruslann00/shroom-text-benchmark-v1", split="test", revision="v1.0.0")
assert len(index) == 1469
```

| Column | Meaning |
| --- | --- |
| `order` | Zero-based row number in the combined test |
| `dataset` | `techqa`, `cuad` or `trivia` |
| `id` | Stable, unique answer key used by the scorer |
| `source_row` | Zero-based physical row in the pinned source file, before filtering |
| `pair_id` | First 24 hex digits of SHA-256 over the serialized question and context |
| `group_id` | Same as pair ID except for CUAD, which groups by contract context alone |
| `row_sha256` | SHA-256 of the complete reconstructed JSON line, including its final newline |

**RAGBench.** Take the entire TechQA and CUAD test shards in file order. Join retrieved documents with two newlines. Align the supplied sentences to the original response in order, ignoring whitespace during alignment. Preserve the original characters within each interval. Normalize trailing periods on sentence keys. Mark the sentences in `unsupported_response_sentence_keys` without assigning types. Cross-check the response flag against the inverse of `adherence_score`. These annotations come from an LLM judge.

**TRIVIA+.** Keep rows with `split == "test"` in file order. Use the supplied article and answer. Map human sentence majority votes `contradicts` and `not-mentioned` to `contradiction` and `unsupported`. Leave `supports` and `supplementary` unmarked. Verify the resulting answer flag against `response_level_label_binary`. The ID uses the upstream index value, which can differ from the physical row.

## Interpretation and versioning

- This test measures support from the supplied context. It does not evaluate retrieval or establish the truth of a claim outside that context.
- Answers sharing evidence are correlated. For paired confidence intervals resample whole groups within each source. TechQA contributes 918 of the 1,256 positive sentences, so also examine per-source scores.
- Only 135 positive answers contain both clean and erroneous sentences. Sentence F1 alone cannot establish that a detector finds the precise wrong word or reasons about causality.
- The test rows were held out for these reference runs. Mixed saw training data from the same tasks. The labels are public and the test has been inspected repeatedly. Use development data for tuning and a fresh held-out evaluation for stronger generalization claims.
- Cite revision `v1.0.0` for these results. The row list, source revisions, normalization and scoring rules are frozen together. Changes to any of them require a new version. [SHA256SUMS](SHA256SUMS) covers the release files.

## Sources and terms

This repository publishes an evaluation index, reconstruction code, scoring code and aggregate metrics. Source texts and converted annotations remain local. The upstream terms apply separately and this release grants no additional rights over the original material.

- [RAGBench](https://huggingface.co/datasets/galileo-ai/ragbench) by Friel, Belyi and Sanyal, [paper](https://arxiv.org/abs/2407.11005), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source tasks are [TechQA](https://huggingface.co/datasets/PrimeQA/TechQA) by Castelli et al. at IBM and [CUAD](https://www.atticusprojectai.org/cuad) by Hendrycks et al. and The Atticus Project. See the [CUAD terms](https://www.atticusprojectai.org/legal/) and [disclaimer](https://www.atticusprojectai.org/disclaimer/).
- [TRIVIA+](https://github.com/amazon-science/hallucination-benchmark-trivialplus#license) by [Chen et al.](https://aclanthology.org/2026.acl-long.680/), [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved. Review the [underlying sources](https://github.com/amazon-science/hallucination-benchmark-trivialplus/blob/main/DATA_DETAILS.md) and their terms, including [MS MARCO](https://microsoft.github.io/msmarco/) for 139 answers. Keep reconstructed data local for noncommercial research.
