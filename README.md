[README.md](https://github.com/user-attachments/files/36481294/README.md)
# RMRN: Relational Manifold Reconstruction Network for Cross-Sensor Hyperspectral Anomaly Detection

**Buqing Cao, Sai Peng, Sheng Lin, Shanpeng Liu, Wenyu Zhao, Xiang Xie, and Jinjun Chen**

[Method](#method) · [Benchmarks](#benchmarks) · [Installation](#installation) · [Data preparation](#data-preparation) · [Training and evaluation](#training-and-evaluation) · [Citation](#citation)

This repository contains the PyTorch implementation of **RMRN** for cross-sensor hyperspectral anomaly detection. RMRN learns how background pixels relate to their neighbors in a labeled auxiliary scene. It then predicts the center pixel’s self-relation from its surroundings in a new scene, even when the sensor has a different number of spectral bands. Large prediction errors indicate potential anomalies.

## Method

For each pixel, RMRN forms a **center self-relation** and a set of **center–neighbor relations** using element-wise products of normalized spectra. A dual window separates the center region from the surrounding pixels that provide context.

| Component | Role in RMRN |
| --- | --- |
| **CFUE** · Cross-Dimensional Feature Unified Encoder | A shared 1D WideResNet extracts spectral features. Learnable queries use cross-attention to map variable-length sequences to fixed-dimensional embeddings. |
| **AROM** · Auxiliary Relation Optimization Module | Supervised contrastive learning and focal loss help distinguish same-class and different-class pixel pairs. The classifier estimates a relation confidence score for each pair. |
| **CWGM** · Confidence-Weighted Gating Module | Averaging pairwise confidence scores yields a window-level homogeneity score. The gate selects reliable background windows and weights their contribution to the prediction loss. |
| **SSPM** · State Space Prediction Module | Bidirectional Mamba scans the surrounding relations in both directions and combines the two endpoint representations to predict the center self-relation feature. |

During training, RMRN minimizes the joint objective

$$
\mathcal{L} = \lambda_1 (\mathcal{L}_{\mathrm{SupCon}} + \mathcal{L}_{\mathrm{Focal}}) + \lambda_2 \mathcal{L}_{\mathrm{pred}},
$$

where $\mathcal{L}_{\mathrm{pred}}$ is a confidence-weighted Smooth L1 loss. At inference, the model bypasses auxiliary supervision and hard gating. It scores every target pixel $j$ by the Euclidean distance between its predicted and observed center features (Eq. 31).

$$
s^j = \left\lVert \tilde{\mathbf f}_c^j - \mathbf f_c^j \right\rVert_2
$$

RMRN requires no fine-tuning on the target scene. Ground-truth masks are used to evaluate detection performance.

## Benchmarks

The paper uses **WHU-Hi-HanChuan (WHHC)** for training and six scenes for testing. The table gives the scene dimensions from Table I and the pixel-level ROC AUC ($\mathrm{AUC}_{DF}$) reported in Table IV.

| Scene | Sensor | Height × width | Bands | AUC<sub>DF</sub> |
| --- | --- | ---: | ---: | ---: |
| WHHC (training) | Nano-Hyperspec | 1217 × 303 | 274 | — |
| SD | AVIRIS | 100 × 100 | 193 | 0.9970 |
| TC-I | AVIRIS | 100 × 100 | 204 | 0.9980 |
| TC-II | AVIRIS | 100 × 100 | 207 | 0.9993 |
| Gainesville | AVIRIS | 100 × 100 | 191 | 0.9976 |
| Salinas | AVIRIS | 120 × 120 | 204 | 0.9999 |
| HYDICE | HYDICE | 80 × 100 | 162 | 0.9991 |

## Installation

Use Linux with an NVIDIA GPU and a CUDA-enabled build of [PyTorch](https://pytorch.org/get-started/locally/). The paper reports experiments on an NVIDIA GeForce RTX 5090D. Run the commands below from the repository root. This example uses Python 3.11 and CUDA 12.8 wheels. Choose the PyTorch build that matches your system.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy scipy h5py scikit-learn pandas matplotlib tqdm einops
python -m pip install mamba-ssm --no-build-isolation
```

Check CUDA and the [Mamba](https://github.com/state-spaces/mamba) installation before loading the data.

```bash
python -c "import torch; from mamba_ssm import Mamba; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python run_experment.py --help
```

## Data preparation

The datasets are distributed separately. See the [WHU-Hi benchmark paper](https://doi.org/10.1016/j.rse.2020.112012) for the training scene. Use MATLAB files readable by `scipy.io.loadmat`. The following layout uses the paper's scene names as local filenames.

```text
data/
├── WHU_Hi_HanChuan.mat
├── WHU_Hi_HanChuan_gt.mat
├── SD.mat
├── TC-I.mat
├── TC-II.mat
├── Gainesville.mat
├── Salinas.mat
└── HYDICE.mat
```

- **Training** — Store the image cube under `WHU_Hi_HanChuan` and the semantic label map under `WHU_Hi_HanChuan_gt` in their respective files.
- **Evaluation** — Each scene file contains `data` with shape `(height, width, bands)` and `map` with shape `(height, width)`. Use `0` for background and `1` for anomalies. The evaluator expects a mask for each scene.

## Training and evaluation

In the paper, we trained RMRN for **20 epochs** with Adam, weight decay, a batch size of **64**, and an initial learning rate of **0.0001**. Polynomial decay uses a power of 2. The encoder has depth 10 and a width multiplier of 2.

> [!IMPORTANT]
> The method and benchmark results above follow the paper. The example below configures the paper’s data split and training schedule for one run. See the [reproduction notes](#reproduction-notes) before comparing results with Table IV.

### 1. Configure the experiment

In [`run_experment.py`](run_experment.py), set the lists inside `main()` for the desired run. These lists take precedence over the corresponding command-line options. This example uses the 3 × 3 inner window and 7 × 7 outer window shown for SD in Fig. 9, leaving 40 surrounding pixels.

```python
temperatures = [0.1]
lambda1s = [0.01]
lambda2s = [0.1]
num_clusters_list = [16]
innersizes = [3]
outersizes = [7]
background_thresholds = [0.8]
```

For the six files above, set the two lists in [`evaluation.py`](evaluation.py) inside `test()`. The `ABU` loader reads the shared `data` and `map` keys for the first four files.

```python
dataname_list = ["ABU", "ABU", "ABU", "ABU", "Salinas", "HYDICE"]
subdataname_list = ["SD", "TC-I", "TC-II", "Gainesville", "Salinas", "HYDICE"]
```

For a single-scene run, keep only the corresponding entry in each list, for example `["HYDICE"]` in both.

### 2. Build the WHHC training cache

Run this once for each window pair to prepare the single training scene specified in Table I. It uses [`datasets.py`](datasets.py) to build the HDF5 cache that the training loader reads directly. Match the window sizes to step 1 and start with a fresh data directory.

```bash
python - <<'PY'
from pathlib import Path
import h5py
from datasets import loaddata
from run_experment import parser

args = parser.parse_args(["--data_dir", "data", "--innersize", "3", "--outersize", "7"])
scene = "WHU_Hi_HanChuan"
cache = Path(args.data_dir) / f"WHU_{scene}_in{args.innersize}_out{args.outersize}.h5"
patches = loaddata("WHU", args, scene, stride=5, train=True)
with h5py.File(cache, "x") as handle:
    for key, value in patches.items():
        handle.create_dataset(key, data=value)
print(cache, patches["data"].shape)
PY
```

If the file exists, the script stops to protect the cache. Reuse it only if the training split and window sizes match. The loader generates target caches automatically during evaluation.

### 3. Launch training

```bash
CUDA_VISIBLE_DEVICES=0 python run_experment.py \
  --data_dir data --dump_path checkpoint \
  --traindata WHU --traindata_sub WHU_Hi_HanChuan \
  --epochs 20 --batch-size 64 --lr 0.0001 --depth 3 -j 2
```

[`cheese_main.py`](cheese_main.py) saves a checkpoint after each epoch and calls [`evaluation.py`](evaluation.py) to evaluate the selected scenes. Use a fresh `--dump_path` for an independent run.

### 4. Inspect the results

| Location | Contents |
| --- | --- |
| `checkpoint/<configuration>/` | Training log and zero-indexed epoch checkpoints (`.pth.tar`) |
| `checkpoint/<configuration>/0-cheese*/` | Evaluation log and min–max normalized MATLAB maps for each scene and epoch |
| `parameter_result/` | Per-scene maximum AUROC across epochs and score types for each parameter combination |

Use the **`score`** map for the center prediction residual. The evaluator also exports `predictions` from the relation classifier and `global_score` from nearest-neighbor smoothing. For a fixed-checkpoint comparison, read the `score` AUROC for that epoch in the log. The maximum in `parameter_result/` can come from another map or epoch.

### Reproduction notes

The network is named `CHEESE` in [`model.py`](model.py). The encoder uses `WideResNet` and `AttentionSetPooling`. The prediction module uses the `dual_endpoint` variant of `Mamba_layer` in [`vit_pytorch.py`](vit_pytorch.py).

- The example uses one configuration across scenes. For the paper's parameter study, see Table II and Figs. 8–9. Changing the query count requires matching the pooling and downstream layer dimensions in `model.py`. The current layers use 16 queries.
- The example configures the data and training schedule only. For exact reproduction, use the center spectrum as the reference in both `CHEESE.forward` and `evaluation.detector` (Eqs. 7–8). In the training gate, average the predicted relation confidences over the outer ring and weight each retained window by that average (Eqs. 22–23).
- Use Euclidean distance for Eq. (31). Take the square root of the evaluator’s squared residual before map normalization when computing threshold-dependent metrics. The square root preserves the ranking used for ROC AUC.

## Citation

If you use RMRN in your research, please cite the manuscript.

```bibtex
@misc{cao_rmrn,
  title  = {Relational Manifold Reconstruction Network for Cross-Sensor Hyperspectral Anomaly Detection},
  author = {Cao, Buqing and Peng, Sai and Lin, Sheng and Liu, Shanpeng and Zhao, Wenyu and Xie, Xiang and Chen, Jinjun},
  note   = {Manuscript}
}
```
