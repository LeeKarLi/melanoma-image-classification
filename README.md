# Melanoma Image Classification

An academic group project exploring a practical question: **how do three pretrained image models compare when melanoma is rare, and what false-positive trade-offs remain?**

## My contribution

My coursework contribution covered image preparation, patient/image split checks, class-imbalance investigation and experiments with ResNet18, DenseNet121 and EfficientNet-B0. The project was a group effort; the preserved coursework notebooks show the original work.

Later portfolio work used AI assistance to organise the supporting code and rerun the models with shared settings. The results below come from those later runs.

## Data and approach

Patients were kept in separate training, validation and test groups, using a patient-level split with seed 42. The supplied splits contain 5,598 training, 1,266 validation and 1,988 test images. Validation includes 29 melanoma-labelled images and 1,237 negative images from 85 patients.

Each model reused pretrained image features and learned a new final decision layer (the “head”). Training used five complete passes through the training images, seed 42, batches of 32 and learning rate 0.0001. The saved model version with the highest validation Average Precision (AP) was selected.

AP summarises precision and recall for the rare positive class. ROC-AUC measures how well scores rank positives above negatives. Neither number is accuracy: AP 0.1302 does not mean 13.02% accuracy. Both scores below come from the same selected model version.

## Recorded validation results

| Model | AP | ROC-AUC | False positives* |
| --- | ---: | ---: | ---: |
| ResNet18 | 0.1302 | 0.7589 | 792 |
| EfficientNet-B0 | 0.1264 | 0.8339 | 451 |
| DenseNet121 | 0.0726 | 0.6691 | 877 |

\* Negative images wrongly flagged as positive, among 1,237 negative validation images. Each model's decision threshold was chosen on validation data to find at least 90% of positives. All three found 27 of 29 (93.1%) and missed two.

ResNet18 had the highest AP, only 0.0039 above EfficientNet-B0. EfficientNet-B0 had higher ROC-AUC and fewer false positives at the achieved sensitivity. These findings describe this recipe and split, rather than a general winner.

## Repository contents

The main notebooks are short reading guides that load saved results without training:

| Model | Reading guide | Preserved coursework |
| --- | --- | --- |
| ResNet18 | [ResNet18 walkthrough](ResNet18.ipynb) | [Original ResNet18 experiments](notebooks/legacy/ResNet18.ipynb) |
| DenseNet121 | [DenseNet121 walkthrough](DenseNet121.ipynb) | [Original DenseNet121 experiments](notebooks/legacy/DenseNet121.ipynb) |
| EfficientNet-B0 | [EfficientNet-B0 walkthrough](EfficientNet-B0.ipynb) | [Original EfficientNet-B0 experiments](notebooks/legacy/EfficientNet-B0.ipynb) |

## Limits and further reading

This is one seed with only 29 positive validation images. The same validation data chose the model version and threshold, so these scores are not an independent final assessment. AP was still improving at the five-pass limit. No new test evaluation was run; older coursework had already used that split. This project does not establish clinical performance.

See the [technical appendix](docs/APPENDIX.md) for advanced rerun notebooks, full records, data requirements and software checks.
