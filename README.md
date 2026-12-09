# simnn: similarity-informed recurrent surrogates for solar process-heat plants

Machine-learning model code for the manuscript:

> M. Usama Siddiqui, Syed M. Zubair. **Similarity-informed recurrent neural surrogates for solar process-heat
> plants with stratified thermal storage.** Submitted to *Energy Conversion and Management*.

A FiLM-conditioned GRU predicts hourly delivery temperature, 20-point stratified tank temperature profiles and
annual solar fraction from 17 dimensional plant parameters and four hourly forcing series. In the
similarity-informed network (N-S), a fixed, parameter-free encoder and decoder derived from the governing plant
equations map dimensional inputs to ten dimensionless similarity groups and scaled forcing, and map outputs back
to dimensional temperatures. The repository includes all principal comparators (`N-D`, `N-D+aug`, `N-Pi`, `N-S`,
`N-S+phys`), the three factorised ablations (`N-PiInv`, `N-Sdd`, `N-Dsfd`), training and evaluation scripts, the
group-space coverage diagnostic (`coverage.py`) and inference-timing benchmarks (`inference_timing.py`).

The packed datasets, trained model checkpoints (`model.pt`) and source data are archived on Zenodo:
https://doi.org/10.5281/zenodo.24854956.

## Repository contents

| Path | Purpose |
|---|---|
| `studies/similarity_nn/encoder.py` | NumPy reference implementation of the fixed similarity encoder and decoder |
| `studies/similarity_nn/models.py` | PyTorch network architectures (`ND`, `NPi`, `NPiInv`, `NS`, `NSphys`, `NSdd`, `NDsfd`) |
| `studies/similarity_nn/train.py` | Training (30,000-step plateau or one-cycle schedules), scale augmentation and test evaluation |
| `studies/similarity_nn/evaluate.py` | Evaluate saved `model.pt` checkpoints on additional packed test sets |
| `studies/similarity_nn/seeds.py` | Multi-seed training runner |
| `studies/similarity_nn/merge.py` | Merge split packed training archives (`train_p1`, `train_p2`) into a single `train/` directory |
| `studies/similarity_nn/coverage.py` | Validation-calibrated group-space nearest-neighbour coverage diagnostic (`d_NN / tau_90`) |
| `studies/similarity_nn/inference_timing.py` | Parameter counts, forward-pass timings and 10,000-plant-year cached screening workload |
| `tests/` | Unit tests for the coverage split and network interface / exact scale invariance |

## Install

```bash
git clone https://github.com/musiddiqui85/simnn.git
cd simnn
pip install -r requirements.txt
```

Requires Python 3.11 or later and PyTorch 2.4+. Run scripts from the repository root as
`python -m studies.similarity_nn.<script>`.

## Data

Download the packed datasets and trained checkpoints from Zenodo and unzip them into the repository root so the
following paths exist:

```
outputs/similarity_nn/train_p1, train_p2   development database (16,384 plant-years, two parts)
outputs/similarity_nn/<test>/packed        packed test sets (test_in, test_climate, test_load, test_group, trnsys_ft_n75)
outputs/similarity_nn/runs_conv            25 principal trained networks (model.pt, summary.json, per-plant CSVs)
outputs/similarity_nn/runs_review          22 additional trained networks (seeds, ablations, width 64, wide augmentation)
```

## Usage

Merge the two packed training parts once before training:

```bash
python -m studies.similarity_nn.merge \
    --parts outputs/similarity_nn/train_p1 outputs/similarity_nn/train_p2 \
    --out outputs/similarity_nn/train
```

Train a model (example: `N-S` at `N = 1,024`, seed 0, 30,000-step plateau schedule):

```bash
python -m studies.similarity_nn.train \
    --kind NS --n 1024 --seed 0 --schedule plateau --steps 30000 \
    --data outputs/similarity_nn --out runs
```

`--kind` accepts `ND`, `NPi`, `NPiInv`, `NS`, `NSphys`, `NSdd`, `NDsfd`. For `N-D+aug`, pass `--kind ND --aug`
(optionally `--aug-min 0.02 --aug-max 80`); for the 64-unit width check, pass `--hidden 64 --tag h64`. Nested
training subsets draw the first `n` rows of one fixed permutation (seed 12345), holding `max(4, n // 10)` plants
for validation and early stopping.

Evaluate saved checkpoints on packed test sets:

```bash
python -m studies.similarity_nn.evaluate \
    --runs outputs/similarity_nn/runs_conv \
    --data outputs/similarity_nn \
    --sets test_in test_climate test_load test_group trnsys_ft_n75
```

Measure forward-pass timing and the 10,000-plant-year cached screening workload:

```bash
python -m studies.similarity_nn.inference_timing \
    --data outputs/similarity_nn \
    --runs outputs/similarity_nn/runs_conv \
    --out timing_out \
    --scan 10000 \
    --train-meta outputs/similarity_nn/train_p1/meta.csv outputs/similarity_nn/train_p2/meta.csv
```

## Tests

```bash
pytest tests
```

## Licence

Code: MIT (see `LICENSE`). Archived data and checkpoints on Zenodo: CC BY 4.0.

## Citation

See `CITATION.cff`. The citation will be updated with volume, pages and DOI upon publication.
