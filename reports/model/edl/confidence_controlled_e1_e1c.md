# Confidence controlled uncertainty analysis E1 and E1c

## Scope and available evidence

The initial protocol in `a9.docx` asks for E1 (auxiliary branch + Beta EDL) versus E1c (auxiliary branch + BCE), using the same validation set, TP/FP matching and confidence bins, with image-level bootstrap confidence intervals. `E1c.docx` supplies three-seed validation summaries for false positive rate (FPR), recall targets, mAP and a reported range of conditional AUROC. The workspace also contains E1 detection details for 3,274 validation images. It does not contain E1c detection-level rows or an E1c checkpoint.

The document values below are therefore a source-reported aggregate, not a fresh detection-level recomputation. The E1 conditional AUROC and image bootstrap are computed from the workspace E1 rows. Because E1c row-level results are absent, a shared-bin, paired image-bootstrap CI for E1 minus E1c cannot yet be calculated.

## Validation FPR results from E1c.docx

FPR is the fraction of negative images with at least one false alarm; lower is better.

| Seed | FPR at recall 0.8 baseline | E1 | E1c | FPR at recall 0.9 baseline | E1 | E1c | mAP50:95 E1 | E1c |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3407 | 3.6% | 2.0% | 2.9% | 14.5% | 10.3% | 8.3% | 0.404 | 0.407 |
| 0 | 6.6% | 2.7% | 3.7% | 16.0% | 10.1% | 13.4% | 0.403 | 0.403 |
| 1 | 3.7% | 1.7% | 2.8% | 12.8% | 11.9% | 13.2% | 0.403 | 0.406 |
| Mean reported | 4.7% | 2.1% | 3.1% | 14.4% | 10.8% | 11.6% | — | — |

E1 has lower FPR than E1c in five of the six seed/recall comparisons. The exception is seed 3407 at recall 0.9, where E1c is 8.3% and E1 is 10.3%. E1c's mAP50:95 is equal to or slightly above E1 in all three seeds; the reported differences are no larger than 0.003.

Using the rounded means, at recall 0.8 the auxiliary BCE control reduces FPR from 4.7% to 3.1% (1.6 percentage points); E1 reduces it further to 2.1% (another 1.0 point). That extra EDL-associated reduction is about 38% of E1's total 2.6-point reduction from baseline. At recall 0.9, BCE reduces FPR by 2.8 points and E1 by another 0.8 point, about 22% of E1's total 3.6-point reduction. These are descriptive decompositions of rounded averages, not causal estimates with uncertainty intervals.

## Confidence controlled uncertainty

The E1 workspace CSV gives conditional AUROC for `u`, with confidence bins fixed at width 0.01 and FP as the positive class:

| Model/class | Conditional AUROC of u |
|---|---:|
| E1 Smoke | 0.5851 |
| E1 Fire | 0.5492 |
| E1 pooled, pair-count weighted | 0.5648 |

The E1c document reports conditional AUROC around 0.55–0.59 and says E1c is slightly higher than E1 (about 0.54). No per-seed, per-class values or row-level detections are included, so that summary cannot be independently recomputed here. The reported range is below 0.60 for both models and does not show a clear uncertainty advantage for EDL.

For E1, Pearson correlation with `1−confidence` is 0.5070 for `u`, and 0.4620 for `1−p`. These are global correlations, not confidence-controlled measures.

The existing E1 image-cluster bootstrap (2,000 replicates, seed 3407, confidence-match tolerance 0.005) reports the following paired-score intervals:

| Class | Pairs | Paired score u | Image bootstrap CI 95% |
|---|---:|---:|---:|
| Smoke | 756 | 0.5886 | [0.5467; 0.6193] |
| Fire | 1,357 | 0.5881 | [0.5572; 0.6102] |

This paired score is the fraction of matched TP/FP pairs where u(FP)>u(TP), with ties counted as 0.5. It is not conditional AUROC, and these intervals compare neither E1 with E1c nor seeds with one another.

## Interpretation

The results support retaining E1 as the current main model if the selection criterion is the lowest average validation FPR: it beats baseline in all six seed/recall cells and has the lowest reported mean FPR at both recall targets. They do not establish that the uncertainty score itself is an effective alarm filter. The reported confidence-controlled AUROC is weak for E1 and E1c, and the E1c document says E1c is slightly higher.

The control comparison suggests the auxiliary BCE branch accounts for a substantial part of the FPR improvement. The additional EDL-associated improvement is consistent across seeds at recall 0.8, but not at recall 0.9. As noted in E1c.docx, each negative half contains about 666 images, making a one percentage point FPR difference roughly 13 images; without seed-level uncertainty intervals, small differences should be treated cautiously.

To complete the originally requested statistical comparison, add E1c detection-level CSVs (same validation image IDs, confidence, class, TP/FP, `u` and `p`) or the checkpoint and evaluation setup. Then recompute E1 and E1c with identical fixed confidence bins and paired image bootstrap, and report the 95% CI for the E1−E1c difference by class and score.

## Artifacts

- `runs/uncertainty_analysis/e1_conditional_results.csv`: recomputed E1 conditional AUROC by fixed 0.01 confidence bins.
- `runs/uncertainty_analysis/e1_matched_summary.csv`: E1 TP/FP confidence matching at tolerances 0.005, 0.01 and 0.02.
- `runs/uncertainty_analysis/e1_bootstrap_results.json`: existing E1 image-cluster bootstrap results.
- `reports/model/edl/confidence_controlled_e1_e1c.md`: this combined report.
