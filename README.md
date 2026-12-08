# Multimodal N-of-1

## Introduction to Multimodal N-of-1

This project is about investigating an analytic pipeline for analysing multimodal N-of-1 trials. N-of-1 trials can be seen as individualized multi-crossover trails, where you are investigating the effect of a treatment within a patient. By aggregating N-of-1 trials, you can also analyze them on a population level.

In a multimodal N-of-1 trial, we are investigating multimodal outcomes such as images for a trial. In the first demo, we are focussing on Images collected during a study of acne, where we investigating whether creme A or creme B improve the skin condition within 5 individuals. The data set was collected by students. [2]

![Vizualisation of a multimodal n-of-1 trial.](assets/MultimodalNof1.png "Multimodal Nof1")


## Methods

In the first trial, a deep-learning predicition model was trained on labeled data to show case, that deep learning could be used to analyse multimodal N-of-1 trials. [2] Nevertheless, the model needs to be trained on labeled data, which might not be avialabale for every study. So, we came up with an unsupervised approach for analysing the data. [1]

![Usage of an Autoencoder in the analysis pipeline.](assets/Autoencoder.png "Analysis Pipeline")


For that, we are training an Autoencoder on the data set to learn image representations and create a lower dimensional feature space. As this embedding space should capture information of the image, we are using them in the analysis step. For that, we further reduce the feature space by using the first principle component and use the value for statistcal hypothesis tests. With that, we are able to use statistical test routines developed over the last years, nevertheless, we are aware that multidemensional tests on the embedding as maximum mean discrepancy could be usefull as well.


## Code Base

The code base consists of many experiments conducted over the last month.


### Structure

- `code`: scripts for creating embeddings and calculating tests results.
- `src`: functionalities

To be set up by the user:
- `data_local`: With subfolders `Acne_Nof1_trial` and `Simulation` where acne pilot data and simulated data are stored, respectively.
-  `data_local/Acne_Nof1_trial` contains 5 subfolders for each study participant
-  `data_local/Simulation` contains subfolders structured as this: rad0_simulated_images, rad1_simulated_images, and so on. Each containing subfolders `no_effect/images`/`strong_effect/images` where the respective simulated images of the radius and effect type are stored.


### Tools and Software

We are using mainly:

- Python
- Pytorch

A set up tutorial, requirements file oder environment is not specified yet.

### Optional DMMD test

`--dmmd` adds [Kirchler et al.'s DMMDTest](https://github.com/mkirchler/deep-2-sample-test)
to the configured tests in `code/scripts/calculate_test_results.py`. Add `--onedim`
for the 1D exports, or use `TESTS_TO_RUN: ["dmmd"]` in a YAML configuration to
select DMMD alone. Install the upstream package in your analysis environment
according to its [installation instructions](https://github.com/mkirchler/deep-2-sample-test#installation).
The upstream requirements are pinned to its original experiment environment.

DMMD passes the exported feature vectors through `torch.nn.Identity()` because
the CSVs already contain the encoder output. Kirchler et al.'s p-value counts
strictly larger permuted statistics, without a plus-one adjustment.

### Simulation jobs on the cluster

Submit embeddings and statistical tests separately from the repository root.
Each command handles one bottleneck dimension and one scenario. Pass
`strong_effect` or `no_effect` explicitly and choose the input and output directories.
Existing scenario folders with `study.csv` can go straight to training.
Activate your Conda environment before submitting jobs so Slurm inherits its
`PATH` and uses its Python.

```bash
conda activate YOUR_ENV
mkdir -p logs
sbatch code/scripts/run_create_embeddings.sh 64 strong_effect "$STUDY_DIR" "$EMBEDDINGS_DIR"
```

The embedding job defaults to the HPI SCI CPU partition `pot-hpi-cpu-batch`.
To request a GPU, add `--partition=gpu-batch --gpus=1` before the script
name in the `sbatch` command.

Here, `STUDY_DIR` is the scenario directory containing `study.csv` (or
`images/study.csv`). `EMBEDDINGS_DIR` is the exact destination for the CSVs.
For the original Detection layout, set `STUDY_DIR` to
`Detection/rad10_no_drift_white_spots_images_resized/strong_effect` or the
corresponding `no_effect` directory. The loader uses the manifest's filenames
and reads the images from `STUDY_DIR/1`. To verify all trial counts and
referenced files before submission, run:

```bash
python -B code/scripts/prepare_cluster_simulation.py strong_effect "$STUDY_DIR" --check-existing
```

Use `1` for the linear 1D autoencoder and choose a separate destination. The
array has ten tasks with up to four running at once. Each task uses its
zero-based array index to select a block. Both models read the same
`sim_parameters.yaml` for the trial IDs, chunk size, learning rate, ten epochs
and a batch size of 16. Both use a 90:10 split by trial. Use
`--config /path/to/parameters.yaml` for another base YAML.
Completed embedding CSVs are reused when an array is resubmitted.

Once the desired embedding export is complete, submit its tests on their own.
Choose a fresh results directory for each scenario, dimension and PCA target.

```bash
sbatch code/scripts/run_calculate_test_results.sh 64 strong_effect \
  "$EMBEDDINGS_DIR" "$RESULTS_DIR" --radius rad10
```

Both dimensions run `t-test`, `lmar1`, `scipy` and `dmmd`. For 64D, the first
three tests default to `PCA1_uni`. Pass `--pca-target PCA1_uni_ind` to test
the PC1 from the PCA fitted separately per trial. Every 64D analysis saves
both score columns per image in `pca_scores_64d.csv`. The two columns use a
PCA per embedding chunk and a PCA per trial, respectively. DMMD uses all 64
encoder values. The 1D analysis uses `Embedding_1` directly for all four tests.

`test_summary.csv` contains four rows for the selected scenario. The field
`proportion_p_lt_alpha` divides the number of significant trials by 1,000.
Missing p-values and trials with constant embeddings are counted separately.
`pvalues_1d.csv` or `pvalues_64d.csv` contains individual p-values. The analysis
uses R's `nlme` via `rpy2`, plus the `deeptest` dependencies for DMMD.

For generated ABAB inputs that have only `radius_10/trajectories.csv`, convert
one scenario first. This writes a new `study.csv` with paths to the original
images. The converter maps `H0` to `no_effect` and `H1` to `strong_effect`.

```bash
python -B code/scripts/prepare_cluster_simulation.py strong_effect \
  "$TRAJECTORIES_ROOT" "$STUDY_DIR" --radius rad10
```

## Literature

1) Schneider J, Gärtner T, Konigorski S (2023). _Multimodal Outcomes in N-of-1 Trials: Combining Unsupervised Learning and Statistical Inference_. [arXiv:2309.06455](https://doi.org/10.48550/arXiv.2309.06455)
2) Fu J, Liu S, Du S, Ruan S, Guo X, Pan W, Sharma A, Konigorski S (2023). _Multimodal N-of-1 trials: A Novel Personalized Healthcare Design_. [arXiv:2302.07547](https://doi.org/10.48550/arXiv.2302.07547)
