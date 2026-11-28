# Revision (November 2026): analyses added in response to the reviewers

Manuscript: *Model-dependent accuracy inflation in machine learning evaluation on public sickle cell imaging datasets*, Discover Artificial Intelligence (revised version).

All notebooks run on Kaggle with the public datasets attached (biomorphnet-scd-datasets, the labelled Tushabe copy, RedTell, and the erythroSight `Morphology_CSV` folder). Each `.ipynb` in `notebooks/` contains the same code as the matching `.py` in `scripts/`.

| Notebook | What it does | Manuscript |
|---|---|---|
| rev1_intervals_boxes_resolution | 95% intervals by source-level bootstrap with retraining (E1); box removal/addition test, hand-crafted (E2); resolution standardisation test (E3); fixed-threshold error rates (E7) | Sects. 2.5, 2.7, 2.8, 3.2, 3.5, 3.6; Table 4, 5; Figs. 3, 7 |
| rev2_networks | Fine-tuned ResNet-18 and EfficientNet-B0, five seeds, naive vs source-held; learning-rate check; error rates; box test on the network (GPU) | Sects. 2.5, 3.2, 3.6; Table 5; Figs. 3, 8 |
| rev3_sheets | Blinded labelling sheets for the reference pairs (E5), the audit of unmatched images (E4) and the label-conflict groups (E8) | Sects. 2.3, 2.4, 3.1, 3.3, 3.7 |
| rev4_grouping | Inflation under six alternative groupings, including the audited repeats | Sect. 3.3; Fig. 5 |
| rev5_erythrosight | All participant partitions, participant-label permutation test, per-participant calls | Sect. 3.2; Tables 4, 5 |
| rev6_boxes_figures | Final hand-crafted box test (boxes at original thickness) and the photo figures | Sect. 3.6; Figs. 8, 9 |

`networks_original/` holds the network notebook of the original submission (frozen ResNet-50 and fine-tuned ResNet-18).
`figures_code/` regenerates all chart figures at 600 dpi (`python make_figures_revision.py`).
`results/` holds the output tables and logs of each run.

## Rater labels (`rater_labels/`)
- `E5_pairs_rater1.csv`, `E5_pairs_rater2.csv`: SAME / DIFF / UNSURE for the 119 reference pairs, labelled independently by the first author (rater 1) and a PhD scholar at SRM Institute of Science and Technology (rater 2), blind to each other and to the similarity scores. `E5_pairs_key.csv` gives the files, classes, similarity and set (original or new) of each pair.
- `E4_audit_rater1.csv`, `E4_audit_rater2.csv`: for 50 unmatched Tushabe images, which of the three most similar images (1, 2, 3) shows the same field, or NONE. `E4_audit_key.csv` gives the files and similarities.
- `E8_conflict_groups_rater1.csv`: visual confirmation of the three groups spanning both classes.

The labelling sheets contain no images; the images are those of the public datasets, which are not redistributed here.
