# Lung Nodule Classification with Hybrid Knowledge Distillation

We train five teacher networks and distill three of them into a small MobileNetV2 to classify lung nodules in CT crops (128x128) as benign or malignant 

## Results

Test set of the `ambiguous` scenario (468 nodules, 93 malignant):

| Model | Parameters | Test AUC |
|---|---|---|
| **MobileNetV2 (student)** | **2.2M** | **88.6%** |
| ViT-Small (its teacher) | 21.7M | 90.6% |
| Swin-B | 86.7M | 86.8% |
| DenseNet-121 | 7.0M | 86.2% |

Selected student: ViT-Small teacher, KL+MSE loss, tau = 4, alpha = 0.8.

## Pipeline

1. **Labels** (`utils.assign_labels`): based on `malignancy_median` and on `EXPERIMENT` in `config.py`. In the `ambiguous` scenario, a nodule is benign if the median is 3 or lower and malignant if it is higher than 3.
2. **Split**: one fixed train/validation/test split by patient (`split_shared.json`), shared by all experiments.
3. **Teachers** (`teacher_models.py`): ResNet-50, DenseNet-121, ViT-Small, Swin-B, and MaxViT-Tiny.
   - Trained on the training set, starting from pretrained weights, with a class-weighted cross-entropy loss
   - The epoch with the best validation AUC is saved. Training stops after 12 epochs without improvement.
4. **Students** (`student_models.py`): MobileNetV2 distilled from ViT-Small, Swin-B, and DenseNet-121. Three best teachers. The best student is selected by validation AUC

The test set is used only for reporting.

## Distillation settings

| Hyperparameter | Values |
|---|---|
| Teacher | ViT-Small, Swin-B, DenseNet-121 |
| Temperature (tau) | 4, 10, 30 |
| Weight (alpha) | 0.25, 0.5, 0.8 |
| Loss | `classic` (KL), `kl_mse`, `kl_focal`, `kl_mse_focal` |

Total: 3 teachers x 3 temperatures x 3 weights x 4 losses = **108 runs**.

## Statistics

Models are compared with a paired bootstrap that resamples patients (2000 resamples). A difference is significant when its 95% confidence interval does not contain 0.

## Files

```
config.py                  experiment, paths, and hyperparameters
utils.py                   dataset, metrics, labels, and split
teacher_models.py          teacher training
student_models.py          student training
requirements.txt           package versions
```

## Installation

```bash
pip install -r requirements.txt
```

A CUDA GPU is recommended

## Data

The data are not included. Set `BASE_PATH` in `config.py` to a folder with this layout:

```
BASE_PATH/
  nodules_metadata.csv                      patient_id, nodule_id, malignancy_median
  <patient_id>/nodule_<nodule_id>_crop.npy  3-slice crop in raw HU, shape (224, 224, 3)
```

## Usage

Choose the scenario in `config.py` (`EXPERIMENT = 'ambiguous'` as in this work or `'strict'` as our previous work), then run:

```bash
python teacher_models.py
python student_models.py      
```

## Outputs

| Path | Content |
|---|---|
| `checkpoints_teachers_<exp>/<model>.pth` | best epoch of each teacher |
| `checkpoints_teachers_<exp>/<model>_history.csv` | metrics of each epoch |
| `checkpoints_teachers_<exp>/teacher_results_summary.csv` | validation and test results of all teachers |
| `checkpoints_students_<exp>/all_val_results.csv` | validation results of all students |

The random seed is 42

## Citation

This work extends our previous paper:

```bibtex
@inproceedings{favoreto2026knowledge,
  author    = {Favoreto, Graciella S. and de Aguiar, Erikson J. and Campos, Leonardo O. and Cazzolato, Mirela T. and Santos, Marcel Koenigkam and Traina, Agma J. M.},
  title     = {Knowledge Distillation with Hybrid Soft--Label Losses for Imbalanced Lung Nodule Classification},
  booktitle = {2026 IEEE 39th International Symposium on Computer-Based Medical Systems (CBMS)},
  year      = {2026},
  pages     = {1066--1071},
  doi       = {10.1109/CBMS69103.2026.00218}
}
```
