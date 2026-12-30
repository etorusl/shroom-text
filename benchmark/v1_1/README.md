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
  - split: train
    path: data/train.parquet
  - split: validation
    path: data/validation.parquet
  - split: test
    path: data/test.parquet
---

# SHROOM Text Benchmark v1.1

**Given a question, retrieved context and a generated answer, which sentences contain an unsupported claim?**
The English test combines 1,469 existing answers from three public datasets. The primary metric is **sentence-level micro F1**. A highlight anywhere on the erroneous sentence counts as a hit. Exact span boundaries and error types are optional.

**The Hub dataset is a frozen index.** To get the questions, documents, answers and labels, run the builder below. It downloads the original files from the authors at pinned revisions, reconstructs the test locally and verifies every row. The [source terms](#sources-and-terms) apply to the underlying data. This is an independent evaluation protocol for noncommercial research.

## What changed in v1.1.0

This release adds **train** and **validation** for the three benchmark sources. The test index, test JSONL, scoring code and reference metrics remain byte-for-byte identical to [v1.0.0](https://huggingface.co/datasets/ruslann00/shroom-text-benchmark-v1/tree/v1.0.0). Training on all three domains is optional. The five-source training files used for the published Mixed result can also be reconstructed with [`--mixed`](#reproduce-the-mixed-training-data).

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| RAGBench TechQA | 1,148 | 302 | 314 |
| RAGBench CUAD | 1,525 | 510 | 510 |
| TRIVIA+ | 2,215 | 310 | 645 |
| **Answers** | **4,888** | **1,122** | **1,469** |
| With at least one error | 1,312 | 305 | 393 |
| Distinct question–context pairs | 3,692 | 890 | 1,124 |
| Sentences | 20,239 | 5,703 | 5,975 |
| Sentences with errors | 3,933 | 1,148 | 1,256 |

TechQA covers technical support, CUAD focuses on contracts and TRIVIA+ covers reading comprehension. Several generators can answer the same question. Use validation for checkpoint selection and threshold tuning. Evaluate the final detector on test.

## Quick start

Use Python 3.10+ and a fresh output directory. Review the [split builder](build_splits.py), [test builder](../v1/materialize.py), [training manifest](splits.json) and [test manifest](../v1/manifest.json) before running.

```bash
python -m pip install "pyarrow>=17" "huggingface_hub>=1"
snapshot=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("ruslann00/shroom-text-benchmark-v1", repo_type="dataset", revision="v1.1.0", token=False))')
python "$snapshot/build_splits.py" --out ./shroom-data
```

- `train.jsonl`, `validation.jsonl` and `test.jsonl` share a schema. Each row has `id`, `prompt`, `context`, `response`, `labels` and `meta`. Feed only `prompt`, `context` and `response` to the detector. IDs can reveal the generator.
- `meta.gold` is 1 if any sentence is marked. `meta.units` gives all sentence intervals. Each gold label contains `start`, `end`, `text` and a nullable `label`. A null type still marks a positive span. A clean answer has `labels=[]`.
- `inputs.jsonl` contains the test IDs and inputs without labels or metadata.
- `sources/` caches downloaded files. Rebuild with `--offline --source-dir ./shroom-data/sources`. Use `--skip-test` to omit the test outputs. The shared upstream TRIVIA+ file contains all partitions.
- For test only, the original command `python "$snapshot/materialize.py" --out ./shroom-data` still works. Existing matching output files are reused.

The builders verify source, index, row and output hashes. The SHA-256 of the full UTF-8 test file is `89e8fa0e3b64261e5c4e425a5c02f225d5f6bb976aa0a483ffd9498bbe1c361f`.

## Reproduce the Mixed training data

The reference Mixed run used the three benchmark sources **plus RAGTruth QA and RAGognize**. Run this command to add the exact training files alongside the standard splits.

```bash
python "$snapshot/build_splits.py" --out ./shroom-data --mixed
```

| Training source | Train | Validation | Supervision |
| --- | ---: | ---: | --- |
| RAGTruth QA | 4,597 | 295 | Typed spans |
| RAGognize | 6,656 | 712 | Untyped spans |
| Three benchmark sources | 4,888 | 1,122 | Sentences |
| **Mixed** | **16,141** | **2,129** | **4,655 and 613 positive answers** |

The command adds `mixed/train.jsonl` and `mixed/dev.jsonl`. They already include the three benchmark sources. Use these two files directly when reproducing Mixed. Both are checked against the original training run's SHA-256 digests. The files use its compact format with `meta.dataset`, interval labels without text, and `meta.units` on dev only. Empty units on the two auxiliary domains indicate native spans. The answer target is `bool(labels)`. Use the standard three-domain files with the sentence scorer below.

The [auxiliary builder](auxiliary.py) retains good-quality QA responses from RAGTruth's training partition and holds out 50 source IDs with seed 2024. RAGognize uses its official training partition. Questions sharing a prompt, context or source article are grouped before assigning roughly 10% of questions to validation with seed 13. Reference answers are excluded. Neither auxiliary domain changes the test.

## Split construction and limitations

The indexes freeze the rows retained in the original Mixed preparation. The test took priority over validation, and both took priority over training. The preparation checked full contexts, source IDs where available, and questions after case folding and collapsing whitespace. CUAD repeats a fixed bank of questions across contracts, so identical questions alone were allowed there.

- From 1,130 validation answers, 8 were excluded for overlap with test. From 4,985 training answers, 90 were excluded for overlap with held-out data and 7 for incompatible span masks on identical inputs. The [manifest](splits.json) breaks down exclusions by source.
- No complete normalized context, answer ID or question–context pair is shared between the three benchmark splits. Individual documents can recur. TechQA train and test share 87 distinct normalized retrieved documents. Of the 157 test question groups, 61 include at least one such document. This limits conclusions about transfer to entirely unseen documents.
- In TRIVIA+ test, five pairs of identical question, context and answer triples have different sentence masks. These ten examples remain in the frozen test for comparability. Training excludes conflicting masks. Identical masks with different type annotations can remain, since the primary score ignores types.

## Test composition

| Source | Answers | Distinct question–context pairs | Answers with errors | Sentences | Sentences with errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| RAGBench TechQA | 314 | 157 | 131 | 2,823 | 918 |
| RAGBench CUAD | 510 | 510 | 38 | 2,458 | 109 |
| TRIVIA+ | 645 | 457 | 224 | 694 | 229 |
| **Total** | **1,469** | **1,124** | **393** | **5,975** | **1,256** |

The remaining 1,076 answers have no marked error. The test includes technical support, contract analysis and reading comprehension. TechQA contains two generated answers per question. CUAD has five questions per contract across 102 contracts. TRIVIA+ contains answers from several generators. No answers were newly generated for this release.

nd offsets below with your predictions. Offsets count Unicode code points in the unmodified response. The start is inclusive and the end exclusive, as in Python's `response[start:end]`. Use an empty list for a clean answer. Include the optional probability `g` of any hallucination for all answers or omit it throughout.

```jsonl
{"id":"example:1","labels":[{"start":10,"end":14}],"g":0.93}
{"id":"example:2","labels":[],"g":0.08}
```

```bash
python "$snapshot/score.py" --verify-v1 --gold ./shroom-data/test.jsonl \
  --predictions ./predictions.jsonl --out ./metrics.json
```

`--verify-v1` checks the exact test file against the release. The [scorer](../v1/score.py) rejects missing, duplicate or extra IDs, invalid spans and predictions marked as truncated. Report overall scores and each source separately. All F1 scores pool counts before computing precision and recall.

| Metric | What counts |
| --- | --- |
| **Sentence F1** (`localization.f1`) | A sentence is predicted positive if a highlight touches at least one of its non-whitespace characters. Each sentence counts once. Highlighting multiple sentences can add false positives. |
| Response F1 (`response.f1`) | An answer is flagged when any span is returned. A correctly flagged answer can still have the wrong sentence highlighted. |
| Character F1 (`char.f1`) | Intersection of predicted and gold character positions, including spaces inside the intervals. Overlapping spans are counted once. |
| Gate AUROC (`gate.auroc`) | Ranking by optional `g` against the binary answer label. The scorer never thresholds `g` or changes the submitted spans. |

## Reference runs

Both runs use Gemma 4 12B IT with a BiGRU localization head. The RAGTruth checkpoint was selected at epoch 4. Mixed continued from this checkpoint on RAGTruth QA, RAGognize, TechQA, CUAD and TRIVIA+ training examples. Step 1,009 was selected on development data. Both decoding thresholds (Gate and top-k) were fixed at 0.5. Numbers below are percentages. [Full counts and per-source results](../v1/reference_metrics.json) were recomputed from the saved predictions.

| Detector | Sentence F1 | Response F1 | Character F1 | Gate AUROC |
| --- | ---: | ---: | ---: | ---: |
| RAGTruth | 50.05 | 45.73 | 40.88 | 78.81 |
| RAGTruth → Mixed | **71.36** | **67.66** | **73.07** | **89.98** |

Mixed flagged 249 of 393 positive answers and highlighted an erroneous sentence in 247 of them. It also flagged 94 of 1,076 clean answers.

## Index and annotation rules

The Hub viewer and the following optional snippet expose the index only.

```python
from datasets import load_dataset

index = load_dataset("ruslann00/shroom-text-benchmark-v1", revision="v1.1.0")
assert {name: len(split) for name, split in index.items()} == {
    "train": 4888, "validation": 1122, "test": 1469
}
```

| Column | Meaning |
| --- | --- |
| `order` | Zero-based row number within this split |
| `dataset` | `techqa`, `cuad` or `trivia` |
| `id` | Stable, unique answer key used by the scorer |
| `source_row` | Zero-based physical row in the pinned source file, before filtering |
| `pair_id` | First 24 hex digits of SHA-256 over the serialized question and context |
| `group_id` | Same as pair ID except for CUAD, which groups by contract context alone |
| `row_sha256` | SHA-256 of the complete reconstructed JSON line, including its final newline |

**RAGBench.** Read the matching TechQA and CUAD shards in file order. Retain the indexed rows, including all test rows. Join retrieved documents with two newlines. Align the supplied sentences to the original response in order, ignoring whitespace during alignment. Preserve the original characters within each interval. Normalize trailing periods on sentence keys. Mark the sentences in `unsupported_response_sentence_keys` without assigning types. Cross-check the response flag against the inverse of `adherence_score`. These annotations come from an LLM judge.

**TRIVIA+.** Keep indexed rows in file order. The upstream values are `train`, `valid` and `test`. Use the supplied article and answer. Map human sentence majority votes `contradicts` and `not-mentioned` to `contradiction` and `unsupported`. Leave `supports` and `supplementary` unmarked. Verify the resulting answer flag against `response_level_label_binary`. The ID uses the upstream index value, which can differ from the physical row.

## Interpretation and versioning

- This test measures support from the supplied context. It does not evaluate retrieval or establish the truth of a claim outside that context.
- Answers sharing evidence are correlated. For paired confidence intervals resample whole groups within each source. TechQA contributes 918 of the 1,256 positive sentences, so also examine per-source scores.
- Only 135 positive answers contain both clean and erroneous sentences. Sentence F1 alone cannot establish that a detector finds the precise wrong word or reasons about causality.
- The test rows were held out for these reference runs. Mixed saw training data from the same tasks. The labels are public and the test has been inspected repeatedly. Use development data for tuning and a fresh held-out evaluation for stronger generalization claims.
- Cite revision `v1.1.0` for the training splits and the unchanged v1 test. The row list, source revisions, normalization and scoring rules are frozen together. Changes to any of them require a new version. [SHA256SUMS](https://huggingface.co/datasets/ruslann00/shroom-text-benchmark-v1/blob/v1.1.0/SHA256SUMS) covers the release files.

## Sources and terms

This repository publishes an evaluation index, reconstruction code, scoring code and aggregate metrics. Source texts and converted annotations remain local. The upstream terms apply separately and this release grants no additional rights over the original material.

- [RAGBench](https://huggingface.co/datasets/galileo-ai/ragbench) by Friel, Belyi and Sanyal, [paper](https://arxiv.org/abs/2407.11005), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source tasks are [TechQA](https://huggingface.co/datasets/PrimeQA/TechQA) by Castelli et al. at IBM and [CUAD](https://www.atticusprojectai.org/cuad) by Hendrycks et al. and The Atticus Project. See the [CUAD terms](https://www.atticusprojectai.org/legal/) and [disclaimer](https://www.atticusprojectai.org/disclaimer/).
- [TRIVIA+](https://github.com/amazon-science/hallucination-benchmark-trivialplus#license) by [Chen et al.](https://aclanthology.org/2026.acl-long.680/), [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved. Review the [underlying sources](https://github.com/amazon-science/hallucination-benchmark-trivialplus/blob/main/DATA_DETAILS.md) and their terms, including [MS MARCO](https://microsoft.github.io/msmarco/) for 536 training, 88 validation and 139 test answers. Keep reconstructed data local for noncommercial research.
- Optional [RAGTruth](https://github.com/ParticleMedia/RAGTruth/tree/c103204b9ce28d6bbad859304bf30de72b8ed8fe) by [Wu et al.](https://aclanthology.org/2024.acl-long.585/), [MIT notice](https://github.com/ParticleMedia/RAGTruth/blob/c103204b9ce28d6bbad859304bf30de72b8ed8fe/LICENSE), © 2023 Particle Media. QA passages and questions derive from [MS MARCO](https://microsoft.github.io/msmarco/) for noncommercial research. Conflict labels map to contradiction and baseless information to unsupported.
- Optional [RAGognize](https://huggingface.co/datasets/F4biian/RAGognize#licensing-information) by [Ridder, Lessel and Schilling](https://arxiv.org/abs/2604.15945), derived from Wikipedia. © Wikimedia Foundation and Wikipedia contributors. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) applies. The local conversion expands the generated responses into separate rows with untyped intervals.
