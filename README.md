# LeafNet 2.0 CNN–SigLIP2 cascades

This study tests whether a lightweight CNN can defer uncertain plant disease
predictions to SigLIP2 while reducing inference energy compared with running
SigLIP2 on every image. The efficient EfficientNet-B0 cascade with the image-only
SigLIP2 expert was selected on grouped validation as the primary configuration.

## Dataset and models

The study uses [the July LeafNet 2.0 snapshot](https://huggingface.co/datasets/enalis/LeafNet2.0/tree/9775fb55e61d951ca63b557b23deafefc34c5840),
configuration `image_caption_unified`, at revision
`9775fb55e61d951ca63b557b23deafefc34c5840`. Obtain authorized access from
the dataset provider. The frozen split contained 185,879 images and 173
classes.

| Split | Images | Purpose |
| --- | ---: | --- |
| Train | 130,116 | Fit model weights |
| Validation | 18,599 | Select checkpoints and compare cascade configurations |
| Calibration | 18,588 | Fit the final routing rules |
| Test | 18,576 | Score fixed configurations |

We evaluated models trained with seeds 42 and 1 and calculated test metrics on all 18,576 test images. We measured inference time and energy three times for each system and seed, using the same 2,048 validation images in batches of 32 on an NVIDIA L4 GPU. Before each measurement, we ran the system on two batches of 32 additional validation images so the GPU could finish any setup needed for its first predictions.

The J/image results use CodeCarbon's recorded energy consumption. The CO₂e logs
use a fixed reference intensity of 470.783 g CO₂e/kWh and a power usage
effectiveness (PUE) of 1.0. The physical Colab region was unverified.

The [published SigLIP2 model](https://huggingface.co/google/siglip2-so400m-patch16-256)
is pinned to revision `e8708ab72d125807e45b36fb7d4e0aacbb59f379`. Its
weight file identity and preprocessing settings are recorded in
[the model source metadata](inputs/pretrained/siglip2_so400m_patch16_256/source.json).
The CNN code specifies the torchvision ImageNet-1K checkpoints.

## Notebooks

The notebooks are written for Colab. Their settings expect the project root
at `/content/drive/MyDrive/LeafNet2_Study`. Set each notebook's project
directory to your study folder when using a different location. In Notebook 03,
enter the ID from your study folder's Google Drive URL in `PROJECT_FOLDER_ID`.
Versions and install commands are in the notebook setup cells.

1. [Notebook 01](notebooks/01_Data_Preparation.ipynb) prepares the frozen data.
   The [dataset analysis notebook](notebooks/Dataset_Analysis.ipynb) produces the
   class-support figure and supplementary counts from the frozen index.
2. [Notebook 02](notebooks/02_Vision_Model.ipynb) trains the CNNs, and
   [Notebook 03](notebooks/03_SigLIP2_Baseline.ipynb) trains the image-only SigLIP2
   expert. Notebook 03 uses the Drive API for checkpoint synchronization.
3. The [knowledge-guided and TaskRes notebook](notebooks/04_SigLIP2_Knowledge_Guided_TaskRes.ipynb)
   trains the knowledge-guided expert and runs the initial TaskRes trial.
   The [head experiments notebook](notebooks/04_SigLIP2_Head_Experiments.ipynb)
   compares additional TaskRes settings and linear classifiers using the
   [frozen-head helper](inputs/siglip2_frozen_head_experiments_v1.py).
4. [Notebook 05](notebooks/05_Cascade_Evaluation_Run.ipynb) compares cascade
   configurations on grouped validation, fits the final routing rules on
   calibration, benchmarks inference on validation images, and evaluates the
   fixed configurations on test images.

## Class descriptions

The [class-description workbook](inputs/class_descriptions_with_plant_names.xlsx)
contains the 173 descriptions used to train the knowledge-guided SigLIP2
expert. We curated one description per class from the caption and
symptom-reference annotations in [LeafNet 2.0](https://doi.org/10.57967/hf/10895)
(Nguyen et al., 2026), focusing on visible leaf characteristics. The source
annotations are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Paper results

The notebooks include selected checks, result tables, and figures from the completed
runs. The exported tables and figures for the paper are available below.

- The final table reports test macro-F1 and expert call rates alongside energy and
  time per validation image. [Accuracy–energy summary](results/cascade_evaluation/accuracy_energy_summary.csv)
- The evaluation also reports [per-seed test metrics](results/cascade_evaluation/test_by_seed.csv),
  [paired confidence intervals](results/cascade_evaluation/paired_test_intervals.csv),
  [calibration settings](results/cascade_evaluation/calibration_summary.csv),
  and [benchmark repeats](results/cascade_evaluation/benchmark_repeats.csv).
- The [grouped-validation ranking](results/grouped_validation/validation_ranking.csv)
  and [per-seed results](results/grouped_validation/validation_by_seed.csv)
  support the selection of the primary configuration.
- [Routing outcomes](results/prediction_comparisons/routing_outcomes_by_seed.csv)
  report errors corrected and introduced on the test split.
- [Image-degradation results](results/image_quality/summary.csv) and their
  [per-seed values](results/image_quality/by_seed.csv) report macro-F1 and
  SigLIP2 call rates under each image condition.
- [Recorded training energy](results/training_energy/training_energy_by_seed.csv)
  reports energy, estimated CO₂e, and counts of unknown or incomplete attempts
  for the four models and two seeds in Appendix C.
- [Dataset analysis](results/dataset_analysis/) contains the class-support figure
  and supplementary class counts.
- [TaskRes](results/taskres/) and [classifier-head experiments](results/frozen_heads/)
  contain supporting validation results. Notebook 05 uses the original
  knowledge-guided expert for the knowledge-guided cascade comparisons.

![Test macro-F1 and validation-benchmark energy per image](results/cascade_evaluation/accuracy_energy.png)

## Inputs for the Colab runs

Dataset images and the original saved model files are stored separately from
this repository. Notebook 01 prepares the study data from the pinned July
revision once access is granted by the dataset provider. The frozen
[dataset metadata](metadata/leafnet2/) documents the split and class order.

Notebook 01 creates `study_protocol.json` when preparing data in a new study folder.
The [data quality report](audits/data_quality_report.json) records the study
settings and reviewed exclusions. Resuming the original data preparation
requires its original protocol and saved preparation files.

Running the main evaluation in Notebook 05 requires the matching frozen
`inputs/data/leafnet2/` tree, the pinned pretrained SigLIP2 weights, and the
original saved model files in the [model input manifest](metadata/notebook_05_model_inputs.csv).
The manifest gives the expected paths and SHA-256 checksums for the
checkpoints, model protocols, validation logits, and cached text banks. Readers
need to obtain these model files separately.

Section 4.3 recalculates the grouped-validation ranking from the 26 saved
validation-score files listed in that section. Obtain those files separately
to repeat the selection step.

Retraining with the same seeds repeats the training procedure. Evaluating newly
trained checkpoints requires a configuration that records those files and
their checksums.

Notebook 05 writes to `cascade_evaluation/cnn_cascade_comparison_run/` under
the study root. Resuming an interrupted run requires its complete run directory.
For a fresh evaluation, set `OUTPUT_DIR` in Notebook 05, Section 1.3, to an empty folder and use the matching study inputs listed above.
