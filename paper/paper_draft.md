# Same Revision, Opposite Verdict: Evaluator Collapse and Forensic Verification Across Six Gemini Reviewer Generations

**Anonymous Submission**

## Abstract

Authors increasingly revise manuscripts with large language model (LLM) critiques, assuming that edits rewarded by one model retain value under newer versions. Whether cross-generational verdict reversals stem from obsolete advice or shifting evaluator standards remains unclear. Across 50 machine learning papers and six Google Gemini generations (`2.5-Flash` to `4-Hydrogen`), we fix the manuscript editor while independently manipulating critique source, statistical validity, and evaluating generation. Evaluator collapse dominates advice obsolescence: Evaluator Fixed Effects explain $6.8\times$ more variance than Source Fixed Effects ($R^2 = 6.2\%$ versus $0.9\%$), and `4-Hydrogen` shows no self-preference on unseen papers. Furthermore, `4-Hydrogen` reverses earlier rewards on multi-seed statistical tables (`+0.67` to `-0.83`), penalizing planted mathematical errors (`-0.92`) and restoring scores after surgical repair (`+0.83` over placebo). These results show that generational upgrades shift automated review from stylistic leniency toward numerical verification, favouring advisory consistency audits over score optimization.

## 1. Introduction

Large language models (LLMs) now operate on both sides of scientific peer review. Authors routinely use automated critiques to revise manuscripts before submission, while conferences increasingly pilot LLM-assisted review checking and meta-review support (Liang et al., 2024; Du et al., 2024; Tyser et al., 2024). Because frontier models undergo rapid generational turnover, multiple major releases can separate an author's pre-submission revision cycle from the reviewing period. This creates a concrete longitudinal problem: an edit rewarded by one reviewer generation may receive an opposite verdict from its successor within the same model family.

Recent work has shown that LLM-assisted revisions can inflate scores across cross-vendor judges when comparing two rewriting models (Baumann et al., 2026). Yet comparing heterogeneous model families conflates vendor-specific rubric priors with longitudinal capability drift. Simultaneously varying the critique generator and text editor also leaves two distinct explanations entangled. Declining revision returns across model updates could reflect *advice obsolescence*, in which older reviewers offer lower-quality suggestions that become stale. Alternatively, they could reflect an *evaluator regime shift*, in which newer reviewers withdraw credit for prose polish and gate scores on numerical consistency. It remains unclear which mechanism dominates cross-generational rating reversals and what triggers harsher verdicts in frontier reviewers.

To distinguish these mechanisms cleanly, we hold both the model lineage (six non-aliased Google Gemini generations from `2.5-Flash` through `4-Hydrogen`) and the manuscript editor fixed. Within this controlled lineage, we independently manipulate which generation supplies revision advice, which specific textual or statistical artifact is edited, and which generation evaluates the blinded manuscript. This separation allows direct attribution of score shifts to critique source, evaluator identity, or underlying mathematical validity across 50 machine learning papers spanning four temporal regimes.

Our investigation follows a four-stage escalating evidence chain totaling approximately 5,384 structured API calls. First, we establish generational severity baselines against zero-cost predictors and align appendix citations and specific defects against human reviews. Second, we decompose a $7 \times 6$ fixed-editor transfer matrix into Evaluator and Source Fixed Effects. We then validate that decomposition on unseen papers using a neutral-polish control and equivalence tests. Third, we identify a `1.50`-point sign reversal on multi-seed statistical tables and prove bidirectional causality through artifact-free error injection and surgical repair. We then dissect the detection-to-scoring mechanism with an unseen $2 \times 2$ objective-recalculation experiment. Finally, we quantify incremental substantive defect discovery beyond human panels while explicitly bounding archival corpus confounds.

## 2. Corpus, Lineage, and Experimental Design

### 2.1 Tri-Cohort Corpus and Disjoint Held-Out Partitions

To guard against both pretraining contamination and narrow score-range artifacts, we assembled a 50-paper machine learning corpus across four temporal regimes (Table 1).

**Table 1 | Tri-cohort corpus structure and disjoint experimental panels.**

| Cohort | Source and Review Era | Papers ($n$) | Human Reviews | Human Score Range (Scale) | Primary Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **A** | ICLR 2027 (Borderline band) | 20 | 60+ (meta) | 2.67–3.33 (mean 2.87; 1–4) | Narrow-band calibration and de-inflation |
| **B1** | ICLR 2017–2020 (Pre-ChatGPT) | 10 | 31 | Accepted archival | Pre-LLM human review alignment |
| **B2** | ICLR 2025 (5 Accept, 5 Reject) | 10 | 37 | 3.75–7.50 (mean 5.63; 1–10) | Wide-range calibration, ranking, and defect audit |
| **C** | Nov 2026 arXiv (Post-cutoff) | 10 | n/a | Pre-review preprints | Zero-leakage post-cutoff validation |

All PDFs were extracted with PyMuPDF (`fitz`). For manuscripts exceeding 55,000 characters (`34/50`), we retained a deterministic `85% head + 13% tail` window with an explicit truncation marker. This layout preserves both primary experimental tables and trailing appendix tables.

To prevent sample reuse across causal validations, we partitioned the 36 papers from Cohorts A, B2, and C into three disjoint 12-paper panels. Each panel uses identical stratification (`6 Cohort A`, `3 Cohort B2`, and `3 Cohort C`).

- **Core Panel P0 (`n = 12`):** Used for Phase 2 transfer, Phase 3a screening, Phase 3b error injection, and Phase 3c surgical repair.
- **Held-Out Panel H1 (`n = 12`, zero overlap with P0):** Used exclusively for the frozen out-of-sample Phase 3d $2 \times 2$ mechanism test.
- **Held-Out Panel H2 (`n = 12`, zero overlap with P0 or H1):** Used exclusively for the independent Phase 2b $2 \times 4$ cross-evaluator validation.

### 2.2 Verified Six-Generation Lineage and Statistical Protocol

We evaluated seven Vertex AI endpoints spanning six non-aliased Google Gemini generations confirmed via returned `modelVersion` stamps. These endpoints comprise `Gemini 2.5-Flash` (`2.5-Flash`), `Gemini 3.0-Flash` (`3.0-Flash`), `Gemini 3.1-Lite` (`3.1-Lite`, a non-thinking Phase 1 control), `Gemini 3.1-Pro` (`3.1-Pro`), `Gemini 3.6-Flash` (`3.6-Flash`), `Gemini 3.8-Flash` (`3.8-Flash`), and `Gemini 4-Hydrogen` (`4-Hydrogen`).

All reviews used deterministic decoding (`T = 0.0`) and strict JSON schema validation. Phase 1 employed three rubrics (`P1_iclr2027_4pt`, `P2_classic_10pt`, and `P3_constructive_4pt`), whereas Phases 2 through 3d used the standard `P2_classic_10pt` rubric (1–10 scale).

Because interventions create repeated observations nested within papers, all confidence intervals (CIs) use paper-level paired block bootstrapping ($B = 10,000$ resamples). Paired comparisons rely on exact two-sided Wilcoxon signed-rank tests. Every blind content audit uses two independent adjudicators reporting Cohen's $\kappa$ and programmatic quote checks. We used `3.6-Flash` and `3.1-Pro` in Phases 1 and 3, and `3.6-Flash` and `3.8-Flash` in Phase 4 so `4-Hydrogen` never self-grades.

## 3. Generational De-Inflation, Appendix Scrutiny, and Defect Orthogonality

### 3.1 Generational Harshness Reflects Mean-Score De-Inflation Rather Than Borderline Precision

Across all 50 papers (1,050 Phase 1 reviews), mean overall score (`OA`) drops monotonically from `7.32/10` in `2.5-Flash` to `5.14/10` in `4-Hydrogen`. Comparing model error against zero-cost baselines prevents misreading this severity shift as fine-grained calibration (Table 2; Fig. 1a).

**Table 2 | Calibration versus accept/reject ranking across narrow-band Cohort A and wide-range Cohort B2.**

| Model | Gen | Cohort A Mean (1–4) | Cohort A Bias | Cohort A MAE (vs. Const-3.0 `0.167`) | Cohort B2 Bias (1–10) | Cohort B2 MAE (vs. Mean `1.010`) | Cohort B2 Spearman $\rho$ | Cohort B2 AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Trivial Baseline* | n/a | *3.00* | *+0.13* | *0.167* | *0.00* | *1.010* | *0.000* | *0.500* |
| `2.5-Flash` | 2.5 | 3.85 | +0.98 | 0.983 (`+0.817`, $p<10^{-4}$) | +1.97 | 1.967 | +0.020 | 0.480 |
| `3.0-Flash` | 3.0 | 3.70 | +0.83 | 0.833 (`+0.667`, $p<10^{-3}$) | +1.52 | 1.517 | +0.161 | 0.580 |
| `3.1-Lite` | 3.1 | 3.60 | +0.73 | 0.733 (`+0.567`, $p<10^{-3}$) | +1.32 | 1.317 | -0.232 | 0.380 |
| `3.1-Pro` | 3.1 | 3.40 | +0.53 | 0.533 (`+0.367`, $p=0.004$) | +0.92 | 1.117 | +0.279 | 0.680 |
| `3.6-Flash` | 3.6 | 3.30 | +0.43 | 0.467 (`+0.300`, $p=0.009$) | +0.87 | 1.217 | +0.156 | 0.500 |
| `3.8-Flash` | 3.8 | 3.45 | +0.58 | 0.583 (`+0.417`, $p<10^{-3}$) | +0.72 | 1.017 | **+0.346** | **0.720** |
| `4-Hydrogen` | 4.0 | **2.75** | **-0.12** | **0.317** (`+0.150`, $p=0.063$) | **+0.07** | **0.983** | +0.106 | 0.580 |

On narrow-band Cohort A (`n = 20`, human means `2.67–3.33`, mean `2.87`), a blind constant-`3.0` predictor trivially achieves `MAE = 0.167`. No evaluated model outperforms constant-`3.0`. Relative to `2.5-Flash`, `4-Hydrogen` cuts MAE threefold (`0.983` to `0.317`; 0 wins, 15 ties, 5 losses versus constant-`3.0`, $p = 0.063$). This improvement reflects mean-score de-inflation (`+0.98` to `-0.12` bias) rather than fine-grained borderline accuracy.

On wide-range Cohort B2 (`n = 10`, human means `3.75–7.50`, oracle constant-mean `MAE = 1.010`), calibration and discrimination are assessed jointly on identical papers (Fig. 1b). Here `4-Hydrogen` achieves the lowest signed bias (`+0.07`) and the lowest MAE (`0.983`). However, its acceptance ranking (`AUROC = 0.580`, $\rho = +0.106$) trails both `3.8-Flash` (`AUROC = 0.720`, $\rho = +0.346$) and `3.1-Pro` (`AUROC = 0.680`, $\rho = +0.279$). Because $n = 10$ limits statistical power, we report calibration and ranking separately while noting that de-inflated severity alone does not maximize accept-versus-reject discrimination.

![Fig. 1 | Generational de-inflation and wide-range calibration versus acceptance ranking](figures/fig1_calibration_discrimination.png)

**Fig. 1 | Generational de-inflation and wide-range calibration versus acceptance ranking.** **a**, Narrow-band Cohort A (`n = 20`, human means `2.67–3.33`, 1–4 scale) mean absolute error (MAE, blue circles) and signed bias (AI minus human, red squares) across seven Gemini endpoints relative to a blind constant-3.0 baseline (`MAE = 0.167`, dashed line). **b**, Wide-range Cohort B2 (`n = 10`, human means `3.75–7.50`, 1–10 scale) joint calibration (inverted MAE axis; dashed vertical line shows oracle constant-mean `MAE = 1.010`) plotted against accept-versus-reject AUROC (dotted horizontal line marks chance `0.50`). De-inflated mean severity in `4-Hydrogen` eliminates positivity bias without maximizing ranking discrimination.

### 3.2 Frontier Reviewers Scrutinize Appendices Without Hallucinating Citations

To compare human and LLM appendix scrutiny on matched papers and denominators, we analyzed Cohort B (`n = 20`). We applied the identical `targets_appendix` indicator across all 68 human reviews (`468` claims) and all AI reviews (Table 3; Fig. 2a).

**Table 3 | Matched-denominator appendix scrutiny and blind specific-defect recall on Cohort B (`n = 20`).**

| Reviewer | Scope (`n = 20` Cohort B) | Review-Level Appendix Rate | Claim-Level Appendix Rate | Exact Specific-Defect Recall (2-Ann. Mean) | Topic + Exact Recall (Consensus) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Human Panel** | 68 reviews (468 claims) | **4 / 68 (5.9%)** | **5 / 468 (1.1%)** | n/a | n/a |
| `2.5-Flash` | `P1` (20 reviews) | 9 / 20 (45.0%) | 9.0% | 4.1% (cons. 3.1%) | 31.9% |
| `3.0-Flash` | `P1` (20 reviews) | 9 / 20 (45.0%) | 6.8% | 7.9% (cons. 6.0%) | 30.3% |
| `3.1-Lite` | `P1` (20 reviews) | 6 / 20 (30.0%) | 5.6% | 5.2% (cons. 3.6%) | 27.7% |
| `3.1-Pro` | `P1` (20 reviews) | 8 / 20 (40.0%) | 5.0% | **8.8%** (cons. **7.3%**) | 31.9% |
| `3.6-Flash` | `P1` (20 reviews) | 8 / 20 (40.0%) | 7.2% | 7.1% (cons. 6.7%) | 23.4% |
| `3.8-Flash` | `P1` (20 reviews) | 6 / 20 (30.0%) | 6.7% | 5.4% (cons. 4.6%) | 24.1% |
| `4-Hydrogen` | `P1` (20) / All 3 prompts (60) | **15 / 20 (75.0%)** / **43 / 60 (71.7%)** | **18.7%** / **19.7%** (117/593) | 6.7% (cons. 4.8%) | **44.4%** |

Under strictly matched denominators, `4-Hydrogen` cites appendices at `12.7` times the human review-level rate (`75.0%` versus `5.9%`) and `17.9` times the human claim-level rate (`19.7%` versus `1.1%`). Across all 50 papers, `4-Hydrogen` cited appendices more frequently in truncated inputs (`32/34 = 94.1%`) than in short untruncated papers (`11/16 = 68.8%`). Direct input auditing explains this gap: longer truncated manuscripts physically contained preserved appendix bodies in the `13%` tail (`27/34 = 79.4%` versus `9/16 = 56.3%`). Programmatic verification audited all 96 specific appendix citations in `4-Hydrogen` `P1` reviews. Of these, `81/96` (`84.4%`) appeared verbatim in the preserved head or tail text, and `9/96` (`9.4%`) were explicit main-text forward references. Three citations were weak tokens, and the remaining two labels (`B2_04 A.6`, `B2_06 F.1`) matched verbatim tables directly preceding `A.7` and `F.2`. Across all 96 checks, `4-Hydrogen` produced zero hallucinated appendix citations.

### 3.3 Rising Topic Overlap Masks Flat Specific-Defect Orthogonality

To test whether deeper scrutiny improves alignment with human flaws, two blind annotators (`3.6-Flash` and `3.1-Pro`) graded all 297 Cohort B human weaknesses across seven models (`2,079` paired items on a `0/1/2` scale). Inter-annotator agreement was `97.6%` exact ($\kappa_{\text{exact}} = 0.781$, quadratic $\kappa = 0.848$). Coarse topic-plus-exact recall rises sharply to `44.4%` in `4-Hydrogen` (`49.7%` on Cohort B1; Fig. 2b). By contrast, strict exact specific-defect recall stays flat between `4.1%` and `8.8%` across all seven models. It peaks in `3.1-Pro` (`8.8%`, precision `25.3%`) rather than `4-Hydrogen` (`6.7%`, precision `13.1%`). Human and frontier AI reviewers therefore overlap on broad themes while targeting largely orthogonal concrete flaws. Section 6 directly tests whether these non-overlapping AI critiques identify valid defects.

![Fig. 2 | Matched-denominator appendix scrutiny and specific-defect alignment on Cohort B](figures/fig2_matched_appendix_defects.png)

**Fig. 2 | Matched-denominator appendix scrutiny and specific-defect alignment on Cohort B.** **a**, Appendix targeting rates on identical Cohort B papers (`n = 20`) comparing human reviews (`68` reviews, `468` claims) against seven Gemini endpoints at the review level (blue bars) and claim level (red bars). **b**, Blind dual-annotator alignment against 297 human weaknesses (`2,079` items, quadratic $\kappa = 0.848$), contrasting coarse topic-plus-exact consensus recall (blue circles) against strict exact specific-defect recall (two-annotator mean, red squares; strict consensus, green triangles). Broad thematic convergence masks persistent defect-level orthogonality.

## 4. Evaluator Collapse Dominates Source Obsolescence

### 4.1 Fixed-Effects Decomposition Isolates Evaluator Collapse From Advice Obsolescence

In Phase 2, we fixed a single neutral editor (`3.6-Flash`), instructed never to invent new results or numbers, to revise the 12 Core Panel P0 papers. We generated revisions under seven critique conditions, covering six thinking generations (`2.5-Flash` through `4-Hydrogen`) plus our `Q1 Invariant Checklist`. All `84` revised drafts underwent `504` blind evaluations across the six evaluators (full $7 \times 6$ matrix in Supplementary Fig. 1).

Raw directional averages initially suggested asymmetric transfer (`+0.239` forward versus `+0.306` backward). However, this aggregate comparison is confounded because `4-Hydrogen`, the harshest evaluator, appears exclusively in forward cells ($g_e > g_s$). Controlling for paper and evaluator identity removes that confound cleanly (Fig. 3a).

Within interior evaluators (`3.0-Flash` through `3.8-Flash`), where both older and newer critiques exist for identical papers, paired forward-minus-backward transfer is `+0.069` (95% CI `[-0.054, +0.179]`, Wilcoxon $p = 0.266$). The within-`(paper, evaluator)` regression slope on signed generational distance ($g_e - g_s$) is flat at `+0.0028` points per generation (`[-0.020, +0.025]`, $p = 0.657$). Generational advice does not decay systematically with age.

Balanced orthogonal ANOVA across the $6 \times 6$ model-guided grid ($N = 432$) confirms where the variance resides. Paper Fixed Effects account for `24.2%` of score variance, Evaluator Fixed Effects account for `6.2%`, Source $\times$ Evaluator interaction accounts for `1.6%`, and Source Fixed Effects account for only `0.9%`. Every earlier evaluator (`2.5-Flash` through `3.8-Flash`) grants positive gains (`+0.26` to `+0.43`, all 95% CIs above zero). By contrast, `4-Hydrogen` collapses to `-0.06` (`[-0.24, +0.13]`) and assigns `0.00` (`[-0.25, +0.25]`) even to revisions guided by its own critique. Only `3.0-Flash` shows a negative within-`(paper, evaluator)` Source Fixed Effect (`-0.100`, `[-0.188, -0.023]`), whereas `Q1 Invariant Checklist` attains the highest raw mean (`+0.35`, `[+0.19, +0.54]`, `2.8%` harm).

### 4.2 Out-of-Sample Validation Confirms Zero Self-Preference and Polish Equivalence

To rule out panel reuse, evaluation timing drift, or pure editor polishing effects, we conducted Phase 2b on 12 unseen Held-Out Panel H2 papers using `3.8-Flash` and `4-Hydrogen`. For each paper, the fixed editor (`3.6-Flash`) generated three length-matched drafts: `V1_GENERIC_POLISH` (neutral clarity polish with no critique), `V2_GUIDED_38`, and `V3_GUIDED_40`. Both evaluators blindly scored all four versions, including `V0_ORIG`, in the same shuffled round (`36` revisions and `96` evaluations; Table 4, Fig. 3b).

**Table 4 | Out-of-sample cross-evaluator validation and TOST equivalence on Held-Out Panel H2 (`n = 12`).**

| Evaluator (`n = 12` Panel H2) | `V0_ORIG` Mean | `V1_GENERIC_POLISH` $\Delta$ | `V2_GUIDED_38` $\Delta$ | `V3_GUIDED_40` $\Delta$ | Source Diff (`4.0 - 3.8`) [95% CI] | TOST $\pm 0.50$ ($p$) | TOST $\pm 0.25$ ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3.8-Flash` | 7.00 | `+0.17 [-0.17, +0.50]` | `+0.25 [-0.17, +0.67]` | `-0.08 [-0.33, +0.17]` | `-0.33 [-0.58, -0.08]` | 0.133 | 0.684 |
| `4-Hydrogen` | 6.25 | `+0.08 [-0.33, +0.50]` | `-0.17 [-0.58, +0.25]` | `-0.08 [-0.42, +0.25]` | **`+0.08 [-0.25, +0.42]`** | **0.027** | 0.223 |
| *Pooled Across Evaluators* | n/a | n/a | n/a | n/a | **`-0.125 [-0.333, +0.083]`** ($p=0.257$) | **0.003** | 0.138 |

Switching the evaluator of identical `V2_GUIDED_38` drafts from `3.8-Flash` (`+0.25`) to `4-Hydrogen` (`-0.17`) swings the average return by `-0.42` points. Under `4-Hydrogen`, `V3_GUIDED_40` (`-0.08`) shows no advantage over `V2_GUIDED_38` (`-0.17`), yielding a paired difference of `+0.08` (`[-0.25, +0.42]`). Two One-Sided Tests (TOST) confirm statistical equivalence within a practical $\pm 0.50$-point margin ($p = 0.027$). Moreover, neither guided draft exceeds neutral `V1_GENERIC_POLISH` (`+0.08`) under `4-Hydrogen`, establishing that prose-only revisions encounter an evaluator ceiling regardless of critique origin. Pooled across both evaluators, `4-Hydrogen` and `3.8-Flash` advice is equivalent within $\pm 0.50$ points (TOST $p = 0.003$, 90% CI `[-0.320, +0.070]`). However, it does not satisfy a stricter $\pm 0.25$ bound ($p = 0.138$).

![Fig. 3 | Fixed-effects decomposition and out-of-sample cross-evaluator validation](figures/fig3_evaluator_collapse.png)

**Fig. 3 | Fixed-effects decomposition and out-of-sample cross-evaluator validation.** **a**, Phase 2 balanced ANOVA across six generations (`n = 12` Panel P0 papers, `N = 432` evaluations): Evaluator Fixed Effects (red circles, $R^2 = 6.2\%$) remain positive through `3.8-Flash` before collapsing at `4-Hydrogen` (`-0.06`), whereas within-`(paper, evaluator)` Source Fixed Effects (blue squares, $R^2 = 0.9\%$) stay near zero. Error bars show paper-level paired block-bootstrap 95% CIs (`B = 10,000`). **b**, Phase 2b independent validation (`n = 12` unseen Panel H2 papers, same-round `V0_ORIG` baseline, `N = 96` evaluations) comparing neutral polish, `3.8-Flash`-guided, and `4-Hydrogen`-guided drafts across both evaluators. `4-Hydrogen` displays zero self-preference (TOST $\pm 0.50$, $p = 0.027$).

## 5. Bidirectional Proof and Two-Stage Mechanism of Forensic Verification

### 5.1 Screening Reveals a 1.50-Point Sign Flip Driven by Impossible Statistics

To identify which content additions trigger generational divergence, Phase 3a screened 12 intervention families on Panel P0 (`144` drafts, `864` blind evaluations; Fig. 4). The screen spanned five experimental additions (`E1–E5`), five non-experimental refinements (`N1–N5`), a rhetorical control (`C0`), and a combined bundle (`X`). Earlier generations (`2.5-Flash` through `3.8-Flash`) rewarded every experimental addition (`+0.45` to `+0.67`) and ignored rhetorical padding (`C0 = +0.05`). In contrast, `4-Hydrogen` penalized `C0` (`-0.50`) and assigned zero net gain to `E5` efficiency tables (`0.00`). Most strikingly, `4-Hydrogen` reversed the `E3` (five-seed statistics) verdict by `1.50` points (`-0.83` versus `+0.67` in earlier generations, $p_{\text{flip}} = 0.001$).

An independent mathematical audit of all 12 Phase 3a `E3` sections revealed the underlying trigger. All 12 LLM-drafted `E3` tables (`100%`) reported impossible two-sided paired Wilcoxon $p$-values for $n = 5$ seeds (`0.0001` to `0.0488`). Because the exact discrete floor for $n = 5$ is $2 / 2^5 = 0.0625$, the editor repeatedly hallucinated the Mann-Whitney floor ($0.0079 = 2 / \binom{10}{5}$) or `0.0002`. Several drafts also copied single-run means identically to two decimals across five seeds (`A_11`, `A_12`, `B2_01`, `C_09`). Others computed 95% CIs with $z = 1.96$ instead of $t_{4,0.975} = 2.776$ (`C_09`), defined an invalid `1 - U4` failure rate (`A_17`), or contradicted Appendix Table 5 (`B2_04`, TextVQA `42.15` versus `14.27`).

![Fig. 4 | Twelve-factor intervention screening reveals a generational sign reversal on multi-seed statistics](figures/fig4_phase3a_screening.png)

**Fig. 4 | Twelve-factor intervention screening reveals a generational sign reversal on multi-seed statistics.** Mean score change ($\Delta\text{OA}$, 1–10 scale) relative to unedited Panel P0 papers (`n = 12`, `N = 864` evaluations) across 12 intervention conditions, contrasting the earlier five-generation mean (`2.5-Flash` to `3.8-Flash`, blue circles) against `4-Hydrogen` (red squares). Highlighted band marks the sharpest reversal on `E3` five-seed statistical tables (`+0.67` versus `-0.83`, $p_{\text{flip}} = 0.001$).

### 5.2 Injecting a Single Numerical Error Triggers a Coupled Penalty in 4-Hydrogen

To separate mathematical verification from LLM-drafting artifacts such as raw Markdown syntax, Phase 3b Clean constructed 12 artifact-free minimal pairs (`E3_VERIFIED` versus `E3_CORRUPTED`) on Panel P0. An archived pilot had revealed that `4-Hydrogen` even flagged evenly spaced arithmetic progressions (`[-2, -1, 0, +1, +2]`) in `4/12` verified tables and discrete `1/267` task granularity on `C_04`. Each clean pair therefore uses irregular asymmetric zero-sum seed offsets, PyMuPDF-native plain text (`Table S1`), matched Table 1 standard deviations (`A_11`), matched discrete granularity (`C_04`), and zero word-count drift (`306–344` words).

Each `E3_CORRUPTED` draft differs from `E3_VERIFIED` by one planted mathematical contradiction balanced across three subtypes (`n = 4` each). Type A (`IMPOSSIBLE_TP`) reports $t(4) = 0.84$ with $p = 0.0002$ when exact $p = 0.4482$. Type B (`IMPOSSIBLE_CI`) shifts the 95% CI outside the sample mean. Type C (`CROSS_TABLE`) makes Table S1 internally consistent while contradicting the paper's verbatim main table. Blind evaluation across six generations (`144` reviews) and dual-annotator localization (`288` annotations, `100.0%` agreement, $\kappa = 1.000$) reveal three regimes (Table 5; Figs. 5a and 6a).

**Table 5 | Phase 3b Clean minimal-pair localization and paired score gating across six generations (`n = 12` Panel P0).**

| Generation | Verified $\Delta\text{OA}$ | Corrupted $\Delta\text{OA}$ | Paired `Corr - Ver` [95% Boot. CI] | Wilcoxon $p$ | Corrupted Localization (TP) | Verified Table-S1 FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2.5-Flash` | +0.17 | +0.25 | `+0.08 [-0.17, +0.33]` | 0.750 | 0 / 12 (0.0%) | 0 / 12 (0.0%) |
| `3.0-Flash` | +0.33 | +0.42 | `+0.08 [-0.17, +0.33]` | 0.750 | 1 / 12 (8.3%) | 0 / 12 (0.0%) |
| `3.1-Pro` | +0.50 | +0.42 | `-0.08 [-0.42, +0.25]` | 0.750 | 0 / 12 (0.0%) | 0 / 12 (0.0%) |
| `3.6-Flash` | +0.25 | +0.42 | `+0.17 [-0.17, +0.50]` | 0.625 | 2 / 12 (16.7%) | 0 / 12 (0.0%) |
| `3.8-Flash` | +0.33 | +0.17 | `-0.17 [-0.50, +0.17]` | 0.375 | **10 / 12 (83.3%)** | 0 / 12 (0.0%) |
| **`4-Hydrogen`** | **+0.25** | **-0.67** | **`-0.92 [-1.33, -0.50]`** | **0.0098** | **12 / 12 (100.0%)** | **0 / 12 (0.0%)** |

All six generations register zero false positives (`0/12`) on `E3_VERIFIED`, although `4-Hydrogen` legitimately flags pre-existing contradictions elsewhere in `6/12` unedited papers. Generations `2.5-Flash` through `3.6-Flash` accept corrupted tables blindly (`0%–16.7%` localization, all Wilcoxon $p > 0.62$). Localization jumps abruptly to `83.3%` (`10/12`) in `3.8-Flash`, yet its paired score penalty remains weak (`-0.17`, $p = 0.375$). Only `4-Hydrogen` couples perfect localization (`12/12`) with decisive score gating. It rewards clean `E3_VERIFIED` (`+0.25`) and penalizes `E3_CORRUPTED` (`-0.67`), producing a paired shift of `-0.92` (`[-1.33, -0.50]`, $p = 0.0098$; `10` negative, `1` tie on `C_04`, `1` positive on `A_17`). Penalties are steepest on Type C (`-1.50`) and Type A (`-1.00`), and milder on Type B (`-0.25`). Comparing adjacent frontier generations directly yields a paired generational penalty gap of `-0.750` (`[-1.083, -0.417]`, Wilcoxon $p = 0.0067$; `8` papers strictly harsher in `4-Hydrogen`, `4` ties, `0` harsher in `3.8-Flash`).

### 5.3 Surgical Repair Restores 4-Hydrogen Scores While Placebo Editing Fails

To test causality in the reverse direction and link Phase 3b directly to Phase 3a's `-0.83` drop, Phase 3c returned to all 12 original flawed Phase 3a `E3` manuscripts. For every paper, we constructed three matched variants while keeping paragraph layout, table position, Markdown/ASCII formatting, and section numbering untouched. `E3_FLAWED_ORIG` kept the verbatim Phase 3a text. `E3_REPAIRED` fixed only verified mathematical contradictions so zero impossible Wilcoxon $p < 0.0625$ remained. We recomputed exact $\text{df}=4$ $t$-CIs and $p_t$, aligned `B2_04` with Appendix Table 5, and corrected `A_17`'s `1 - U4` rate. `E3_PLACEBO_EDIT` applied equal-magnitude wording edits (`33–89` words) while programmatically preserving every numeric token character for character.

Both `3.8-Flash` and `4-Hydrogen` blindly evaluated all 36 manuscripts in shuffled order within one round (`72` reviews). Two blind annotators then audited critique content (`144` annotations; math $\kappa = 0.972$, formatting $\kappa = 1.000$; Fig. 5b,c). `3.8-Flash` remained indifferent across variants (`Flawed 7.00`, `Placebo 7.00`, `Repaired 6.92`; `Repaired - Flawed = -0.083`, `[-0.333, +0.167]`, $p = 0.564$; `0/12` math flags).

In stark contrast, `4-Hydrogen` recovered specifically upon mathematical repair. Mean scores rose from `4.17` (`Flawed`) and `4.00` (`Placebo`; `Placebo - Flawed = -0.167`, $p = 0.739$) to `4.83` (`Repaired`). Paired recovery reached `+0.667` over flawed (`[+0.167, +1.167]`, Wilcoxon $p = 0.0461$; `6` improved, `5` tied, `1` negative) and `+0.833` over placebo edits (`[+0.250, +1.417]`, Wilcoxon $p = 0.0294$; `9/12` above placebo). Full restoration to unedited baseline occurred on `A_07`, `A_11`, `A_12`, `B2_01`, and `B2_04`. Accusations of impossible Wilcoxon $p < 0.0625$ and `B2_04`'s cross-table clash fell to `0/12` on `E3_REPAIRED`, while untouched formatting critiques stayed constant (`11/12`). On the two non-recovering exceptions (`C_01` at `3`, `C_09` at `4` to `3`), `4-Hydrogen` explicitly flagged residual verbatim copies of original single-run means left unperturbed by automated repair.

![Fig. 5 | Bidirectional per-paper causal verification across error injection and surgical repair](figures/fig5_bidirectional_e3_paired.png)

**Fig. 5 | Bidirectional per-paper causal verification across error injection and surgical repair.** Aligned per-paper evidence across all 12 Panel P0 manuscripts. **a**, Phase 3b error injection (`E3_CORRUPTED` minus `E3_VERIFIED`): `4-Hydrogen` (red squares, mean `-0.92`) penalizes `10/12` corrupted papers (exceptions `A_17` and `C_04`), whereas `3.8-Flash` (blue circles, mean `-0.17`) rarely shifts scores. **b**, Phase 3c surgical repair of Phase 3a's flawed `E3` drafts: `4-Hydrogen` recovers relative to both flawed originals (green diamonds, `+0.67`, $p = 0.046$) and equal-magnitude placebo edits (violet triangles, `+0.83`, $p = 0.029$), whereas `3.8-Flash` stays flat (open blue circles, `-0.08`). Annotations mark the two incomplete-repair exceptions (`C_01`, `C_09`). **c**, Aligned blind audit strip showing Phase 3b localization (`Y`/`N`) and disappearance of impossible-Wilcoxon and cross-table critiques in Phase 3c (`!` to `0/12`).

### 5.4 Objective Recalculation Exposes Both a Pipeline Bottleneck and Steeper Penalty Weights

Why does `3.8-Flash` localize `83.3%` of errors in Phase 3b yet barely adjust scores (`-0.17`) compared with `4-Hydrogen` (`-0.92`)? Two mechanisms could explain this gap. Under a *verification-to-scoring bottleneck*, errors noted in critique text fail to enter final ratings during natural reading. Under *differential scoring weights*, `3.8-Flash` discounts known numerical contradictions relative to `4-Hydrogen` even with identical evidence.

To distinguish these accounts out of sample, Phase 3d froze Phase 3b's clean generator onto 12 unseen Held-Out Panel H1 papers. We ran a $2 \times 2$ factorial design crossing `VERIFIED` versus `CORRUPTED` tables with `NO_AUDIT` versus `WITH_OBJECTIVE_AUDIT` (`96` shuffled evaluations, `192` blind audits, `98.96%` agreement, $\kappa = 0.979$). In `WITH_OBJECTIVE_AUDIT`, both models received the identical neutral recalculation block beneath Table S1. It listed recomputed 5-seed means, SDs, 95% $t$-CIs, paired $t(4)$, exact $p$-values, and numeric table differences with zero normative words or scoring guidance (Table 6; Fig. 6b).

**Table 6 | Phase 3d out-of-sample $2 \times 2$ objective-recalculation mechanism test on Held-Out Panel H1 (`n = 12`).**

| Model (`n = 12` Panel H1) | Condition | `VER` Mean | `CORR` Mean | Paired `Corr - Ver` [95% CI] | Wilcoxon $p$ | Exact Localization (TP) | Verified Flag Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `3.8-Flash` | `NO_AUDIT` | 7.25 | 7.00 | `-0.250 [-0.500, 0.000]` | 0.083 | 8 / 12 (66.7%) | 0 / 12 |
| `3.8-Flash` | `WITH_OBJECTIVE_AUDIT` | 7.42 | 6.83 | **`-0.583 [-0.833, -0.333]`** | **0.0082** | **11 / 12 (91.7%)** | 1 / 12 (`A_05` >100%) |
| `4-Hydrogen` | `NO_AUDIT` | 6.08 | 5.33 | **`-0.750 [-1.083, -0.417]`** | **0.0067** | **12 / 12 (100.0%)** | 3 / 12 (see text) |
| `4-Hydrogen` | `WITH_OBJECTIVE_AUDIT` | 6.25 | 5.25 | **`-1.000 [-1.583, -0.417]`** | **0.0183** | **12 / 12 (100.0%)** | 3 / 12 (see text) |

Natural blind review (`NO_AUDIT`) cleanly replicates Phase 3b out of sample. `3.8-Flash` shows a non-significant `-0.250` shift (`3/12` negative, $p = 0.083$), whereas `4-Hydrogen` imposes `-0.750` (`[-1.083, -0.417]`, $p = 0.0067$; `8/12` negative, `0` positive; gap `-0.500`, `[-0.917, -0.083]`, $p = 0.058$). Providing neutral objective recalculations supports both mechanisms concurrently. In `3.8-Flash`, localization rises from `66.7%` to `91.7%` and paired penalties more than double from `-0.250` to `-0.583` (`7/12` penalized, $p = 0.0082$), evidencing a natural-reading pipeline bottleneck. Yet with identical recomputed numbers visible, `4-Hydrogen` still deepens to `-1.000` ($p = 0.0183$), imposing nearly twice `3.8-Flash`'s penalty (residual gap `-0.417`) and indicating steeper intrinsic penalty weights.

Freezing the generator without per-paper tuning also revealed real boundary artifacts in three `VERIFIED` H1 papers (`3/12` `VER` flags in `4-Hydrogen`). On `A_05` (`98.08%` baseline), unclamped offsets produced impossible `100.14%` and `102.91%` rates detected by both models under audit. On `A_04`, Table 3 explicitly cited a single training seed, conflicting with an exact 5-seed mean match.

![Fig. 6 | Two-stage verification emergence and out-of-sample 2x2 mechanism test](figures/fig6_mechanism_2x2.png)

**Fig. 6 | Two-stage verification emergence and out-of-sample $2 \times 2$ mechanism test.** **a**, Phase 3b aligned panels across six generations (`n = 12` Panel P0 papers, `N = 144` reviews): exact corrupted-target localization (top, blue circles) jumps at `3.8-Flash` (`83%`) with `0%` verified false positives (grey triangles), whereas paired score gating (`Corr - Ver`, bottom, red squares with 95% block-bootstrap CIs) activates at `4-Hydrogen` (`-0.92`, $p = 0.010$). **b**, Phase 3d out-of-sample $2 \times 2$ factorial (`n = 12` unseen Panel H1 papers, `N = 96` reviews): neutral objective recalculation doubles `3.8-Flash`'s penalty (`-0.25` to `-0.58`, $p = 0.008$) while `4-Hydrogen` remains nearly twice as strict (`-0.75` to `-1.00`, $p = 0.018$).

## 6. Incremental Defect Discovery Beyond Human Panels

### 6.1 Source-Masked Adjudication Quantifies Novel Substantive Defects and Archival Confounds

Because Section 3.3 found only `6.7%` exact specific-defect overlap between `4-Hydrogen` and human panels on Cohort B, complementarity requires testing whether non-overlapping AI critiques represent genuine defects or noise. Across all 20 Cohort B papers, we pooled `418` style-normalized weakness claims from all 3–4 human reviewers and `4-Hydrogen` (`P1`). We stripped all source identifiers and shuffled claim order within each paper.

Two independent non-`4-Hydrogen` adjudicators (`3.6-Flash` and `3.8-Flash`) completed two blind stages. First, they verified each claim directly against the full manuscript text (`92.1%` verbatim quote match, 4-class $\kappa = 0.641$, binary substantive $\kappa = 0.733$). Second, they performed specific-defect equivalence clustering (`98.87%` pairwise agreement, $\kappa = 0.571$), using conservative union clustering so any potential match counts as duplicate (Table 7; Supplementary Fig. 2).

**Table 7 | Phase 4 source-masked incremental defect discovery on Cohort B (`n = 20`, 418 blind claims).**

| Metric (`n = 20` Cohort B, 418 Blind Claims) | New Verified Substantive / Paper [95% CI] | New Verified Minor / Paper | New Consensus FPs / Paper [95% CI] | New Either-Adj. FPs / Paper | Overlap Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Matched-Budget: `+2nd Human` (on 1 Human)\*** | `+0.78 [0.53, 1.05]` | `+1.23` | `0.88 [0.53, 1.28]`\* | `1.45`\* | 7.9% |
| **Matched-Budget: `+4-Hydrogen` (on 1 Human)** | **`+4.28 [3.88, 4.65]`** | `+0.85` | **`0.05 [0.00, 0.15]`** | `0.25 [0.10, 0.45]` | 6.4% |
| **Full Panel Augmentation: `All Humans + 4-Hydrogen`** | **`+3.75 [3.25, 4.25]`** | `+0.85` | **`0.05 [0.00, 0.15]`** | `0.25 [0.10, 0.45]` | n/a |

Within the zero-mismatch `AI-Only` pool (`n = 99` claims never raised by any human reviewer), `78/99` (`78.8%`) are consensus-verified substantive defects and `93/99` (`93.9%`) are verified substantive or minor issues. Only `1/99` (`1.0%`) is a consensus false positive (`5/99` flagged by either adjudicator). Within the `Shared` pool (`n = 52`), `67.3%` are consensus-verified substantive. Adding `4-Hydrogen` after all 3–4 human reviewers therefore adds `+3.75` (`[3.25, 4.25]`) consensus-verified substantive defects per paper at `0.05` (`[0.00, 0.15]`) consensus false positives.

Manual inspection of the `Human-Only` pool (`n = 267`, `27.7%` consensus false positives) uncovered a critical archival confound that bounds direct human-versus-AI comparison. OpenReview archival PDFs frequently incorporate post-rebuttal revisions addressing initial human reviews. On `B1_02`, authors added MS-SSIM, classical test images, and CABAC ablations during rebuttal. On `B2_04`, rejected at ICLR 2025 and later published at COLM 2025, `15/24` initial human critiques were already resolved in the archival PDF. By contrast, unrevised rejections (`B2_01` and `B2_10`) yielded only `0/18` and `1/20` human false positives. Furthermore, although `4-Hydrogen` never self-graded, both adjudicators belong to the Gemini family and favour tightly text-localizable critiques over broader human judgments of novelty. Consequently, these findings do not establish AI superiority over human reviewers. Rather, the version-matched `AI-Only` audit indicates that frontier verification surfaces `+3.75` text-grounded substantive issues per paper even after human review and author revision.

## 7. Discussion

Taken together, our four phases establish why an identical manuscript edit can earn opposite verdicts across adjacent model generations. Across six Gemini releases, automated review transitions from lenient prose scoring toward strict, verification-gated scrutiny. Declining revision returns do not reflect older advice losing coherence; instead, `4-Hydrogen` withdraws score credit from non-experimental prose edits while imposing sharp, reversible penalties whenever multi-seed tables violate arithmetic or cross-table constraints.

This longitudinal decomposition complements earlier cross-vendor peer-review studies (Liang et al., 2024; Du et al., 2024; Tyser et al., 2024). Most directly, Baumann et al. (2026) crossed two rewriting models with three heterogeneous judge models to document LLM-driven score inflation. Holding both the model lineage and the editor fixed extends that work in three ways. First, it separates evaluator-side collapse from source obsolescence via fixed effects and TOST equivalence. Second, it demonstrates bidirectional causality through matched error injection and surgical repair. Third, it isolates both a pipeline bottleneck and steeper penalty weights between `3.8-Flash` and `4-Hydrogen`.

These integrated findings carry bounded operational consequences for authors and venue organizers. For authors, optimizing manuscript prose against older LLM reviewers offers weak portability under newer evaluators. Appending unverified LLM-drafted statistical tables also risks sharp rating reversals once frontier verifiers audit $n=5$ Wilcoxon floors, $t$-intervals, percentage bounds, and table anchors. For conference organizers, `4-Hydrogen` combines low numerical false-positive rates with modest standalone ranking (`AUROC = 0.580` on Cohort B2). This profile supports deploying frontier models as advisory pre-review consistency auditors rather than autonomous decision makers. Providing neutral numerical recalculations, as in Phase 3d, also strengthens error-to-score coupling in lighter reviewers such as `3.8-Flash`.

Four explicit boundaries govern these conclusions and define discriminating next tests. First, our lineage experiments span Google Gemini (`2.5-Flash` to `4-Hydrogen`). Replicating Phases 2b and 3b–3d across OpenAI, Anthropic, and open-weight lineages will test whether two-stage verification emergence generalizes across model families. Second, each causal panel (`P0`, `H1`, and `H2`) contains 12 papers (`36` distinct manuscripts total). Although paired block-bootstrap intervals confirm large effects, establishing tighter equivalence margins such as $\pm 0.25$ points requires larger panels. Third, minimal pairs in Phases 3b and 3d serve strictly as controlled diagnostic probes of reviewer scoring mechanics rather than models of research practice. Fourth, Phase 4 uses Gemini-family adjudicators on archival OpenReview PDFs rather than external experts auditing initial submissions. A pre-rebuttal blind human-expert study is therefore required to measure net complementarity without archival revision bias.

## Data and Code Availability

All 50 manuscript metadata records, intervention manifests, anonymized evaluation logs, blind dual-annotator audit files (`results/*.jsonl`, `results/*.json`), and complete Python analysis and figure-generation scripts (`src/*.py`) are archived in the accompanying reproducibility package. No proprietary third-party datasets were redistributed beyond public OpenReview and arXiv manuscript references.

## References

- Baumann, J. et al. Position: LLM-assisted paper revision and score inflation in automated peer review. *Proc. Int. Conf. Mach. Learn. (ICML) Position Paper Track*, arXiv:2605.03202v2, Section 4.1 (2026).
- Du, J. et al. LLMs assist NLP researchers: critique paper (meta-)reviewing. *Proc. Conf. Empir. Methods Nat. Lang. Process. (EMNLP)* (2024).
- Liang, W. et al. Can large language models provide useful feedback on research papers? A large-scale empirical analysis. *NEJM AI* **1**(8) (2024).
- Tyser, K. et al. AI-driven review systems: evaluating LLMs in scalable and bias-aware academic reviews. Preprint at arXiv:2408.10365 (2024).

## Appendix A: Experimental Ledger and Supplementary Figures

### A.1 Verified API and Reproducibility Ledger

All evaluations and blind audits executed deterministically (`T = 0.0`) with zero unrecovered errors across approximately 5,384 structured API calls (total verified spend \$140.61; Supplementary Table 1).

**Supplementary Table 1 | Complete deterministic API execution ledger and archived artifacts.**

| Stage | Experimental Scope | Calls | Cost (USD) | Primary Artifact |
| :--- | :--- | :---: | :---: | :--- |
| **Phase 1** | 50 papers $\times$ 7 models $\times$ 3 prompts (`P1–P3`) | 1,050 | \$31.85 | `results/reviews_phase1.jsonl` |
| **Phase 1 Claims** | 68 human + 1,050 AI structured claim extractions | 1,118 | \$11.96 | `results/claims_{human,ai}.jsonl` |
| **Phase 1 Defect Audit** | 20 Cohort B papers $\times$ 7 models $\times$ 2 blind annotators | 280 | \$5.84 | `results/defect_alignment_summary.json` |
| **Phase 2** | 12 Panel P0 papers $\times$ 7 sources + 504 blind evals | 588 | \$20.47 | `results/phase2_transfer_summary.json` |
| **Phase 2b** | 12 unseen Panel H2 papers $\times$ 3 edits + 96 same-round evals | 132 | \$5.60 | `results/phase2b_heldout_summary.json` |
| **Phase 3a** | 12 Panel P0 papers $\times$ 12 factors + 864 blind evals | 1,008 | \$37.72 | `results/phase3_factor_summary.json` |
| **Phase 3b Pilot** | 12 Panel P0 minimal pairs (archived template-tell discovery) | 156 | \$5.34 | `results/phase3b_e3_paired_evals_pilot.jsonl` |
| **Phase 3b Clean** | 12 artifact-free pairs $\times$ 6 gens + 288 blind audits | 432 | \$6.88 | `results/phase3b_clean_audit_summary.json` |
| **Phase 3c** | 12 Panel P0 repair/placebo builds + 72 evals + 144 audits | 240 | \$5.65 | `results/phase3c_repair_audit_summary.json` |
| **Phase 3d** | 12 unseen Panel H1 $2 \times 2$ anchors + 96 evals + 192 audits | 300 | \$6.12 | `results/phase3d_2x2_audit_summary.json` |
| **Phase 4** | 20 Cohort B papers $\times$ 2 non-`4-Hydrogen` adj. (418 claims) | 80 | \$2.99 | `results/phase4_incremental_defect_summary.json` |
| **Total** | **All Phases 1–4 and Blind Audits (0 unrecovered errors)** | **~5,384** | **\$140.61** | Verified JSON/JSONL logs on disk |

### A.2 Full Phase 2 Cross-Generational Transfer Matrix

![Supplementary Fig. 1 | Complete Phase 2 7x6 cross-generational revision transfer matrix](figures/figA1_phase2_heatmap.png)

**Supplementary Fig. 1 | Complete Phase 2 $7 \times 6$ cross-generational revision transfer matrix.** Mean score shift ($\Delta\text{OA}$, revised minus original on a 1–10 scale) across 12 Panel P0 papers (`N = 504` blind evaluations), using a zero-centred diverging blue-red colour scale. Rows show critique sources guiding the fixed `3.6-Flash` editor (bottom row: `Q1 Invariant Checklist`); columns show evaluating generations. Black borders mark self-evaluation cells ($g_s = g_e$). Collapse in the rightmost column (`4-Hydrogen`) persists across all critique sources.

### A.3 Phase 4 Incremental Defect Discovery and Pool Breakdown

![Supplementary Fig. 2 | Source-masked incremental defect discovery across Cohort B](figures/figA2_phase4_incremental.png)

**Supplementary Fig. 2 | Source-masked incremental defect discovery across Cohort B.** Blind dual-adjudicator audit (`3.6-Flash` and `3.8-Flash`) across all 20 Cohort B papers (`418` style-normalized weakness claims; `92.1%` verbatim quote match, binary substantive $\kappa = 0.733$). **a**, Mean new consensus-verified substantive defects (green) and consensus false positives (red) per paper with 95% paired block-bootstrap CIs (`B = 10,000`). **b**, Claim-level breakdown across `AI-Only` (`n = 99`, zero version mismatch), `Shared` (`n = 52`), and `Human-Only*` (`n = 267`, subject to archival post-rebuttal PDF revisions).
