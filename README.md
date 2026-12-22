# Road crack segmentation: classical image processing vs. deep learning

Which pixels of a road photograph belong to a crack? This project answers the question with hand-built image processing,
with neural networks and with a mix of both, and checks how each one copes with roads it has never seen.

Final project of BBL588E Advanced Topics in Image Analysis, Istanbul Technical University, Fall 2026, by Alper Kutay Özbek.

![Photographs, labels and predictions of four methods](figures/qualitative.png)

*White: crack found. Orange: false alarm. Blue: missed crack. The examples are picked by rule (75th and 25th percentile of the
scores), not by hand.*

## Methods

| | Approach | Code |
|---|---|---|
| **A** | Classical: pre-processing → noise reduction → crack enhancement → thresholding → shape filter. Six variants, among them Frangi, Gabor, black-hat and Canny | `crack/classical.py` |
| **B** | Deep: U-Net and DeepLabV3+ (ResNet-34), SegFormer (MiT-B0), all pre-trained on ImageNet | `train.py` |
| **C** | Hybrid: U-Net that gets a classical filter response as an extra input channel | `train.py --extra frangi` |

![Steps of the black-hat pipeline on one photograph](figures/pipeline_blackhat.png)

**Protocol.** Networks learn from 270 DeepCrack images, with 30 more for choosing the epoch. Classical parameters are tuned on
100 of the DeepCrack training images. The test sets are used only after everything is fixed:

| Test set | Images | Role |
|---|---:|---|
| DeepCrack | 237 | same source as the training data |
| CrackForest | 118 | unseen source: thin cracks |
| Crack500 | 1,124 crops | unseen source: coarse asphalt |

## Results

All scores are for the crack class, in %, counted over all pixels of a test set. Networks: mean ± standard deviation of three
seeds. Training uses DeepCrack only.

<!-- main -->
| Method | DeepCrack F1 | DeepCrack IoU | CrackForest F1 | CrackForest F1, 2 px | Crack500 F1 | ms / image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frangi + fixed threshold | 70.4 | 54.3 | 42.4 | 66.2 | 23.9 | 408 |
| Gabor bank + Sauvola | 67.8 | 51.3 | 46.1 | 68.8 | 33.5 | 85 |
| Black-hat + Sauvola | 78.5 | 64.6 | 49.2 | 67.2 | 27.3 | 59 |
| Sobel + Sauvola | 57.4 | 40.3 | 30.6 | 50.5 | 12.7 | 30 |
| Intensity + Sauvola | 82.4 | 70.1 | 2.3 | 3.1 | 31.5 | 14 |
| Canny | 51.3 | 34.5 | 0.7 | 0.9 | 9.4 | 10 |
| U-Net (ResNet-34) | 83.8 ± 0.9 | 72.2 | 48.3 ± 6.0 | 68.5 | 33.2 ± 4.2 | 6 |
| U-Net (ResNet-34) + Frangi | 83.9 ± 0.8 | 72.3 | 54.7 ± 0.3 | 77.3 | 31.4 ± 5.8 | 411 |
| DeepLabV3+ (ResNet-34) | 83.9 ± 0.4 | 72.3 | 48.3 ± 5.9 | 67.3 | 37.8 ± 6.5 | 5 |
| SegFormer (MiT-B0) | 82.1 ± 1.1 | 69.7 | 54.0 ± 2.2 | 75.2 | 54.6 ± 1.8 | 7 |
<!-- /main -->

*"2 px" accepts a pixel within two pixels of the label. Times are for DeepCrack images: classical methods on one core of a Ryzen 7
7800X3D, networks on an RTX 4090; the hybrid includes the Frangi filter on the CPU.*

<!-- findings -->
- **On familiar photographs a simple pipeline comes close to the networks.** Dark-pixel thresholding reaches F1 82.4 on DeepCrack, U-Net 83.8.
- **It does not transfer.** The same pipeline drops to 2.3 on CrackForest, where cracks are thin and pale. With a black-hat step it scores 49.2, level with U-Net (48.3).
- **A Frangi input channel helps U-Net on CrackForest, but not everywhere.** The change is +6.0 [−0.3, +12.2] points and positive in all 5 seeds, although the interval still touches zero. On Crack500 there is no gain (33.2 without, 31.4 with).
<!-- /findings -->

![Precision-recall curves](figures/pr_curves.png)

### Does more training data help on unseen roads?

The networks were trained again with extra images. The 237 DeepCrack additions are its test set, so those models are scored on
CrackForest only. The columns with 237 additions use five seeds and the same number of weight
updates as the 270-image baseline. The last column uses three seeds and twice the updates, and its change is measured against the
same three seeds of the baseline.

<!-- data -->
| CrackForest F1 | 270 DeepCrack | + 237 DeepCrack | + 237 Crack500 | + all Crack500 |
| --- | ---: | ---: | ---: | ---: |
| U-Net | 48.9 ± 4.5 | 51.5 ± 4.0 | 53.7 ± 1.6 | 53.6 ± 1.6 |
| U-Net + Frangi | 54.8 ± 1.4 | 55.9 ± 1.8 | 55.2 ± 2.7 | 57.5 ± 2.0 |
| DeepLabV3+ | 48.3 ± 4.3 | 46.5 ± 4.0 | 49.0 ± 5.2 | 52.1 ± 1.3 |
| SegFormer | 54.1 ± 2.0 | 48.0 ± 5.4 | 48.2 ± 5.9 | 53.6 ± 1.5 |
| **Mean** | **51.5 ± 2.1** | **50.5 ± 2.4** | **51.5 ± 1.6** | **54.2 ± 0.7** |
| Change [95% CI] |  | −1.1 [−4.3, +2.1] | +0.0 [−2.8, +2.8] | +2.9 [−4.5, +10.3] |
<!-- /data -->

<!-- data_text -->
None of the additions gives a clear gain on CrackForest. On Crack500 itself the picture is different: the mean F1 of the four networks goes from 39.3 to 72.5 with all Crack500 training crops, and 237 crops are already enough for 71.2. In these experiments the source of the added images mattered more than their number.
<!-- /data_text -->

![CrackForest F1 for every model and seed](figures/training_data.png)

![Two Crack500 examples](figures/crack500_examples.png)

*Crack500, before and after training on it: gaps between stones look like cracks to a model that has never seen such asphalt.*

### Which filter should the hybrid use?

Three seeds each:

<!-- hybrid -->
| U-Net input | DeepCrack F1 | CrackForest F1 |
| --- | ---: | ---: |
| RGB | 83.8 ± 0.9 | 48.3 ± 6.0 |
| RGB + Frangi | 83.9 ± 0.8 | 54.7 ± 0.3 |
| RGB + Gabor | 83.3 ± 1.1 | 54.6 ± 5.0 |
| RGB + Frangi + Gabor | 82.7 ± 0.8 | 55.4 ± 3.9 |
<!-- /hybrid -->

### What does each classical step contribute?

One step is removed or replaced at a time:

<!-- ablation -->
| F1 | Intensity + Sauvola, DeepCrack | Intensity + Sauvola, CrackForest | Black-hat + Sauvola, DeepCrack | Black-hat + Sauvola, CrackForest |
| --- | ---: | ---: | ---: | ---: |
| full pipeline | 82.4 | 2.3 | 78.5 | 49.2 |
| without pre-processing | – | – | 80.7 | 49.1 |
| without noise reduction | 75.9 | 19.4 | 73.3 | 26.7 |
| without crack enhancement | – | – | 71.4 | 0.3 |
| without local threshold (global Otsu) | 45.9 | 8.4 | 53.7 | 9.6 |
| without local threshold (best fixed) | 71.7 | 2.6 | 78.3 | 27.2 |
| without morphology | 82.5 | 2.2 | 77.5 | 45.5 |
| without component filter | 76.6 | 9.4 | 73.6 | 28.0 |
| without all post-processing | 76.6 | 9.3 | 73.4 | 28.8 |
<!-- /ablation -->

### Limits

- Differences of a few points on CrackForest are often within the variation between seeds. The intervals above are paired
  95% confidence intervals over only three or five seeds.
- DeepCrack has photographs that were cut into several images. Twelve test images share a photograph with the training set;
  scores without them are in `results/report/leakage.json`. The validation images overlap with training in the same way.
- Six Crack500 photographs appear in the test set and again, rotated, in training or validation. These copies are left out of
  training and validation (`crack/data.py`).

## Run it

Python 3.12. `requirements.txt` holds the versions of the published runs. The commands use `.venv/bin/python`; on Windows, work in
Git Bash and write `.venv/Scripts/python.exe` instead.

```sh
# environment
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt --torch-backend=auto

# DeepCrack and CrackForest
mkdir -p data
git clone --depth 1 https://github.com/cuilimeng/CrackForest-dataset.git data/CFD
curl -L -o data/DeepCrack.zip https://github.com/yhlleo/DeepCrack/raw/master/dataset/DeepCrack.zip
mkdir data/DeepCrack && unzip -q data/DeepCrack.zip -d data/DeepCrack

# main comparison
.venv/bin/python run_classical.py --eval-only      # published parameters; without the flag they are tuned again
FORCE=1 ./run_queue.sh "unet none 0" "unet none 1" "unet none 2" \
    "unet frangi 0" "unet frangi 1" "unet frangi 2" \
    "deeplabv3plus none 0" "deeplabv3plus none 1" "deeplabv3plus none 2" \
    "segformer none 0" "segformer none 1" "segformer none 2"
./rebuild.sh                                       # summary, figures and the tables of this page
```

One training run takes about four minutes on an RTX 4090. CUDA, Apple MPS or the CPU is picked automatically. `FORCE=1` trains
again although the result files are already here. Network scores will differ slightly on other hardware.

<details>
<summary>Extra experiments (training data, Crack500, Gabor inputs)</summary>

They need Crack500: get the `CRACK500` folder from https://github.com/fyangneil/pavement-crack-detection and copy the crops and masks
of the official split to `data/Crack500/{train,val,test}/` as `<name>.jpg` and `<name>.png`. Finished runs are skipped, so delete
`results/report/runs/` to train them again. The scoring scripts need the weights and predictions of the runs above.

```sh
export PYTHONUTF8=1 PYTHONPATH=.
JOBS=4 ./run_report_queue.sh                       # 46 runs
.venv/bin/python report/warm_cache.py              # Frangi channel of Crack500
JOBS=4 ./run_crack500_queue.sh                     # 32 runs
.venv/bin/python report/eval_crack500.py           # DeepCrack-only methods on Crack500
.venv/bin/python report/tune_both.py               # classical pipelines tuned on both datasets
.venv/bin/python report/leakage.py                 # shared photographs
.venv/bin/python report/analyse.py                 # results/report/report.json
.venv/bin/python make_readme.py
```

</details>

## Repository

| Path | Content |
|---|---|
| `crack/` | dataset loaders, classical pipeline, metrics |
| `run_classical.py` | tuning, test and ablation of the classical pipelines |
| `train.py`, `run_*.sh` | training and evaluation of the networks, and the lists of runs |
| `per_image.py`, `summarize.py`, `make_figures.py`, `make_readme.py` | per-image scores, summary, figures, the tables above |
| `report/` | analysis scripts of the extra experiments |
| `results/summary.json` | all scores of the main comparison |
| `results/runs/`, `results/report/runs/` | one file per training run: settings, history, test scores |
| `results/classical_best.json`, `results/classical_tuning.log` | tuned parameters and the full tuning trace |
| `results/report/` | results of the extra experiments |

Model weights, probability maps and the datasets are not included.

## Datasets

The photographs in the figures belong to the authors of these datasets. Please get the data from them and follow their terms.

- **DeepCrack**: Y. Liu, J. Yao, X. Lu, R. Xie, L. Li, "DeepCrack: A deep hierarchical feature learning architecture for crack
  segmentation", *Neurocomputing* 338, 2019. [Repository](https://github.com/yhlleo/DeepCrack)
- **CrackForest**: Y. Shi, L. Cui, Z. Qi, F. Meng, Z. Chen, "Automatic road crack detection using random structured forests",
  *IEEE T-ITS* 17(12), 2016. Non-commercial research use only. [Repository](https://github.com/cuilimeng/CrackForest-dataset)
- **Crack500**: L. Zhang, F. Yang, Y. D. Zhang, Y. J. Zhu, "Road crack detection using deep convolutional neural network", *IEEE ICIP*
  2016; F. Yang et al., "Feature pyramid and hierarchical boosting network for pavement crack detection", *IEEE T-ITS* 21(4), 2020.
  [Repository](https://github.com/fyangneil/pavement-crack-detection)
