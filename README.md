# MEKAN: evidence attribution for multimodal conversational recommendation

*MEKAN: Attributing Multimodal, Knowledge and Narrative Evidence in Conversational Recommendation*.

## Reproduce

```bash
pip install -r requirements.txt
bash run_all.sh                 # downloads the public data, then runs everything (several hours on 2 cores)
python ../paper/build_paper.py out          # fills the paper's tables and text from out/results.json
python ../paper/figures/make_results.py out/results.json
```

## Files

| File | Purpose |
|---|---|
| `src/common.py` | data loading; split A/B/C by user |
| `src/channels.py` | 35 evidence channels, entity linker, projection towers, identity control |
| `src/fusion.py` | narrative-aware gate, additive fusion, interaction head |
| `src/evalfull.py` | exact rank among all 47,071 tracks; metrics |
| `src/03_select.py`, `03b_select.py` | model selection, validation split C only |
| `src/04_experiments.py` | main comparison, ablations, Shapley subsets, robustness, GRU gate |
| `src/05_ltr.py`, `06_openmodels.py`, `02b_neural_baselines.py` | baselines |
| `src/07_cpcd.py`, `07b_cpcd_relation.py` | transfer to human dialogues |
| `src/08_analysis.py` | bootstrap, randomisation tests, Shapley values, `out/results.json` |
| `logs/` | output of the runs that produced the paper |
| `out/*.npz` | rank of the correct track for every turn, model and seed |

## Notes on the runs

- The main run was stopped once during evaluation to replace a slow matrix product by an equivalent faster one.
  Models were not retrained: training log in `04_main_train.log`, evaluation log in `04_main.log`.
- The first LambdaMART run was discarded. Candidates were in a fixed order and ties were resolved in favour of the
  correct track, which inflated its score. Candidates are now shuffled and ties get the mean rank.
- The seeds of one group of fusion models differ in initialisation and share the order of the training batches.

## Data licences

TalkPlayData is CC BY-NC-ND 4.0 and is not redistributed here. CPCD is CC BY 4.0 (Google LLC).
