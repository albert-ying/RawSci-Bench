# RawSci-Bench

**Benchmarking general-purpose frontier language models against domain-trained specialists on pure raw scientific records, with zero tools and zero fine-tuning.**

[**Interactive Explorer**](https://lab.kejunying.com/rawsci-bench/) · [**Companion Essay**](https://kejunying.com/blog/general-models-raw-scientific-data/) · [**Ying Lab**](https://lab.kejunying.com/)

![RawSci-Bench interactive hero showcase](assets/hero.png)

## Overview

Most scientific AI benchmarks evaluate models on human-written summaries, textbooks, or multiple-choice questions. **RawSci-Bench** skips secondary text and hands frontier language models the raw scientific records directly (protein, RNA and DNA sequences, SMILES graphs, 1H/13C NMR peak lists, tandem MS/MS spectra, ranked single-cell gene expression, 12-lead ECG, multi-channel EEG, crystal CIF files, clinical ICU series, and raw medical, astronomical and satellite images) using each benchmark's own test split, units, question, and native evaluation code.

Every run executes as a single-turn pure LLM call inside an isolated empty directory with all tools, code execution, web search, and external context disabled (`0 tools · 0 code · 0 fine-tuning`).

### Key Findings (v2: 51 Main Benchmarks + 2 Post-Cutoff Controls, 7 Frontier Models, 22,980 Scored Answers)

- **100% frontier matrix coverage:** Claude Fable 5.2, Claude Opus 5.5, GPT-6.2 Sol, and GPT-6.2 Astra completed all 51 main benchmarks plus 2 post-cutoff controls (53 of 53); Gemini 4 Neon, Gemini 4 Hydrogen, and Gemini 3.8 Flash completed all 43 non-image text benchmarks plus 2 post-cutoff controls (45 of 45, excluding 8 image tasks unavailable in the text-only CLI).
- **Against the published specialist spectrum (46 benchmarks with multi-model literature leaderboards):** Taking the best of 7 frontier models on each task, a zero-shot language model outright beats the **entry-level published specialist on 36 of 46 tasks (78%)**, beats or matches the **median published specialist on 35 of 44 tasks (80%, 95% CI)**, and matches or beats the **SOTA specialist on 23 of 46 tasks (50%, 95% CI; 14 outright point wins)**.
- **Causality (record removal):** Removing the raw record from the prompt unit by unit significantly lowers accuracy on **91 of 135** paired tests (33 of 48 Claude Opus 5.5, 28 of 45 GPT-6.2 Sol, 30 of 42 Gemini 4 Neon) and raises accuracy on **0**.
- **Post-cutoff proofs:** Frontier models beat all persistence/drift baselines on strictly post-cutoff **NEON** aquatic water-temperature forecasts (1.013 to 1.269 CRPS vs 2.012 to 2.225 baselines) and predict long-range C-beta contacts on **40 newly deposited July to November 2026 PDB chains** at 25.5% to 39.2% precision (collapsing to 1.8% to 2.7% on shuffled chains, and scoring higher on 27 novel chains than on 13 close homologs).
- **Channel and representation ablations (5 controls):** Full RDKit SMILES traversal randomization + component shuffling on **USPTO-MIT** leaves accuracy unchanged (0.925 to 0.950 randomized vs 0.950 to 0.975 canonical across 3 models); masking all 4 textbook hormone markers on **scGPT hPancreas** leaves accuracy at 0.850 to 0.925; negative controls catch 3D coordinate indifference on **ProteinShake** and 7 of 40 exact UniProt accession recall on **CARE**.

## Frontier Leaderboard

Normalized skill maps trivial baseline to `0` and the metric ceiling to `1`; specialist position maps baseline to `0` and the strongest published domain specialist to `1`.

### Common 43 Text Benchmarks (All 7 Models)

| Model | Median Skill | Median vs SOTA | Above Baseline (95% CI) | Beats Entry Spec | Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Claude Fable 5.2** | **0.539** | 0.764 | 36 / 42 | 31 / 39 | 43 / 43 |
| **Gemini 4 Neon** | 0.521 | **0.810** | 32 / 42 | 26 / 39 | 43 / 43 |
| **Claude Opus 5.5** | 0.450 | 0.652 | 30 / 42 | 22 / 39 | 43 / 43 |
| **Gemini 4 Hydrogen** | 0.425 | 0.656 | 29 / 42 | 23 / 39 | 43 / 43 |
| **GPT-6.2 Astra** | 0.370 | 0.632 | 28 / 42 | 19 / 39 | 43 / 43 |
| **GPT-6.2 Sol** | 0.352 | 0.592 | 28 / 42 | 20 / 39 | 43 / 43 |
| **Gemini 3.8 Flash** | 0.333 | 0.486 | 26 / 42 | 19 / 39 | 43 / 43 |

### All 51 Benchmarks (Including 8 Vision Tasks)

| Model | Median Skill | Median vs SOTA | Above Baseline (95% CI) | Beats Entry Spec | Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Claude Fable 5.2** | **0.526** | **0.709** | 40 / 48 | 33 / 46 | 51 / 51 |
| **Claude Opus 5.5** | 0.442 | 0.631 | 34 / 48 | 24 / 46 | 51 / 51 |
| **GPT-6.2 Sol** | 0.400 | 0.588 | 33 / 48 | 21 / 46 | 51 / 51 |
| **GPT-6.2 Astra** | 0.399 | 0.600 | 33 / 48 | 19 / 46 | 51 / 51 |

## Intrinsic Signal vs. Pretraining Literature (Two Orthogonal Axes)

To separate intrinsic in-record reasoning from entity/literature priors and perceptual tokenization limits, all 51 benchmarks are decomposed along two independent axes:

### Axis 1: Knowledge Source

| Knowledge Regime | Tasks | Best vs SOTA | Beat Entry | Beat Median (95% CI) | Beat SOTA pt (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Zero-entity / de novo signal (all)** | 22 (+2 post-cutoff) | 0.701 | 9 / 18 (50%) | 5 / 17 (9 / 17) | 1 / 22 (6 / 22) |
| *Sparse / token-native zero-entity subset* | 9 (+2 post-cutoff) | 0.733 | 6 / 7 (86%) | 4 / 6 (5 / 6) | 1 / 9 (5 / 9) |
| *Dense waveform and raw image subset* | 13 | 0.689 | 3 / 11 (27%) | 1 / 11 (4 / 11) | 0 / 13 (1 / 13) |
| **2. Domain rules and structural priors** | 17 | 0.911 | 16 / 16 (100%) | 9 / 16 (15 / 16) | 6 / 17 (7 / 17) |
| **3. Entity- and literature-coupled records** | 12 | 1.035 | 11 / 12 (92%) | 6 / 11 (11 / 11) | 7 / 12 (10 / 12) |

### Axis 2: Input Channel

| Input Channel | Tasks | Best vs SOTA | Beat Entry | Beat Median (95% CI) | Beat SOTA pt (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sparse, discrete or symbolic tokens** | 38 | 0.852 | 33 / 35 (94%) | 19 / 33 (31 / 33) | 14 / 38 (22 / 38) |
| **Dense continuous waveforms and raw images** | 13 | 0.689 | 3 / 11 (27%) | 1 / 11 (4 / 11) | 0 / 13 (1 / 13) |

![RawSci-Bench task explorer and orthogonal breakdown](assets/task_explorer.png)

## Repository Structure

```text
RawSci-Bench/
├── rawbench/
│   └── rawbench.py              # Core converter, runner, leakage checker, and native scorer harness
├── benchmarks/
│   ├── kept_v2_manifest.json    # Exact manifest of v2 tasks, post-cutoff controls, and ablations
│   ├── specialists_strongest.json
│   ├── specialists_spectrum.json # Primary-source verified Entry / Median / SOTA specialist tables
│   └── tasks/<task_id>/         # Per-benchmark card.json, checks.json, prepare.py, scorer.py, scores.json
├── data/                        # All verified v2 summary CSVs powering the website and paper figures
├── scripts/                     # Analysis, paired statistics, post-cutoff, and ablation audit scripts
├── site/                        # Interactive explorer generator (build_site.py, template.html, DESIGN.md)
├── figures/                     # Publication figure scripts (make_figures.py)
└── assets/                      # README preview graphics
```

## Quick Start

Inspect the evaluation harness commands:

```bash
python3 rawbench/rawbench.py --help
```

Every score table behind the website and figures lives in `data/` (`tests.csv`, `scores.csv`, `specialist_spectrum.csv`, `specialist_spectrum_summary.csv`, `pairs_strict.csv`, `paired_specialist.csv`, `channel_controls.csv`, `prospective.csv`, `post_contacts.csv`, and `memory_checks.csv`). Each task directory under `benchmarks/tasks/<task_id>/` stores its exact `card.json`, validation checks (`checks.json`), native scorer (`scorer.py` where custom), source manifest, and per-model scores (`scores.json`).

## Citation

```bibtex
@misc{ying2026rawscibench,
  title  = {RawSci-Bench: General-purpose language models predict from raw scientific records},
  author = {Ying, Kejun Albert},
  year   = {2026},
  url    = {https://github.com/albert-ying/RawSci-Bench}
}
```

## License

MIT License. Individual source scientific datasets retain their original licenses as documented in each task's `card.json` and `source-manifest.json`.
