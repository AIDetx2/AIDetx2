# Machine Learning

This folder contains all the scripts and resources used for the development, training, evaluation, and experimentation of the machine learning (ML) models employed in AIDetx2. It includes feature extraction and model training scripts, as well as scripts developed for evaluating model performance, comparing different configurations, and conducting the experiments presented in the dissertation.

## Repository Structure

The following structure provides an overview of the main folders and their respective contents:

```text
Machine_learning/
│
├── AI_model/
│   ├── Feature Extraction Scripts
│   ├── model_train.py
│   └── model_train_updated.py
│
├── Binary_model/
│   ├── Feature Extraction Scripts
│   └── model_train.py
│
├── Features/
│   ├── Feature Extractor
│   ├── Individual Feature Implementations
│   └── Features.md
│
└── metrics/
    ├── block_generation
    ├── blocks/
    ├── feature_permutation/
    ├── grid_seatch/
    ├── hybrid_texts/
    ├── mlvsdl/
    ├── models_metrics/
    ├── seeds/
    ├── stride/
    ├── unseen_test/
    └── window_comparison/
```

## Execution Requirements

The scripts were developed and tested using Python 3.11.7.

The main dependencies include:

- **scikit-learn:** Traditional machine learning classifiers, preprocessing pipelines, cross-validation, and performance evaluation.
- **XGBoost:** Implementation and training of the XGBoost classifier.
- **PyTorch:** Deep learning model evaluation and related operations.
- **pandas:** Dataset loading, manipulation, and feature processing.
- **NumPy:** Numerical computations and data manipulation.
- **joblib:** Model serialization and loading.
- **Matplotlib:** Generation of plots and visualizations.
- **Other dependencies:** Additional packages may be required depending on the specific experiment and script.

Make sure the required dependencies are installed before executing the scripts. If a `requirements.txt` file is provided in the repository, it can be used to install the dependencies:

```bash
pip install -r requirements.txt
```

Otherwise, the required packages should be installed individually.

## AI_Model

This folder contains the scripts for feature extraction and model training for the multiclass LLM attribution task, which aims to identify the language model responsible for generating a given text.

Two feature extraction scripts are available:

- `extract_ids.py`: Extracts features from the entire AI-generated dataset and stores them in a single file.
- `extract_ai_final.py`: Extracts features while splitting the dataset into training, validation, and test sets. The split considers the `doc_id` field to ensure that samples originating from the same document remain in the same partition, preventing data leakage between sets.

Consequently, two model training scripts are provided:

- `model_train.py`: Uses the complete feature file, performs the 70/15/15 train/validation/test split, and trains and evaluates the different classifiers.
- `model_train_updated.py`: Uses the feature files that have already been divided into training, validation, and test sets, following a similar training and evaluation procedure.

**Input and output:**

The feature extraction scripts require the AI-generated dataset as input, containing the text samples and their corresponding LLM labels and document identifiers (`doc_id`).

Depending on the script used, the extracted features are either saved into a single feature file or separated into training, validation, and test files.

The model training scripts use these feature files to train and evaluate the classifiers. The resulting trained models, evaluation metrics, and other experimental outputs are saved in the corresponding output directories configured in the scripts.

## Binary_Model

This folder contains the scripts for feature extraction and model training for the binary classification task, which distinguishes between human-written and AI-generated text.

The feature extraction scripts process the complete dataset, containing both human-written and AI-generated samples, and store the extracted features in a single file.

- `extract.py`: Extracts features from the complete binary classification dataset and saves them into a single feature file.

The `model_train.py` script is responsible for training and evaluating the different classifiers. It takes the previously generated feature file, performs a 70/15/15 train/validation/test split, and trains the classifiers for the binary detection task.

**Input and output:**

The feature extraction scripts require the complete binary classification dataset, containing both human-written and AI-generated samples, as input.

The extracted features are stored in a single file, which is subsequently used by `model_train.py` for training and evaluation.

The training script generates the trained classifiers and their corresponding evaluation results, saving the outputs in the configured output directories.

## Features

Contains the feature extraction framework and the individual implementations of the features employed by the ML models.

The main components include:

- `feature_extractor.py`: Main feature extraction script, responsible for processing input texts and combining the different feature implementations into a structured feature representation.
- `features.py`: Contained the implementations of all the features used by the ML models.

See `Features.md` for a detailed description of the implemented features and their respective extraction methods.

## Metrics

### Block Generation

This section contains the scripts responsible for generating text blocks of different sizes from the test portion of the dataset, for both classification tasks.

- `extract_ai_final.py`: Generates text blocks of different sizes from the AI-generated portion of the test dataset, used for the multiclass LLM attribution task.
- `extract_ids_final.py`: Generates text blocks of different sizes from the complete test dataset, containing both human-written and AI-generated samples, used for the binary classification task.

Both scripts implement a batching mechanism to improve processing throughput and reduce the time required for block generation. Additionally, checkpoint files are employed to save intermediate progress, allowing the process to resume from the last saved checkpoint without having to restart the entire operation.

These optimizations were introduced because generating blocks for the different configurations is computationally expensive, particularly when processing large datasets.

The following scripts are responsible for generating blocks with different stride values while keeping the window size fixed:

- `stride_experiment_binary.py`: Generates blocks with different stride values for the binary classification task.
- `stride_experiment_multiclass.py`: Generates blocks with different stride values for the multiclass LLM attribution task.

### Block Size Experiment

The `blocks` folder contains the scripts developed to evaluate the influence of different text block sizes on model performance.

The previously generated test blocks are evaluated using the corresponding final trained classifiers. Several performance metrics are calculated, and plots are generated to facilitate the comparison between block sizes.

Two scripts are provided:

- `block_size_evaluation_binary.py`: Evaluates all generated test block sizes using the final binary classification model. It calculates several metrics, including accuracy, F1-score, error rate, and class-specific F1-scores, generating plots to compare the results across different block sizes.
- `block_size_evaluation_multiclass.py`: Performs the same evaluation for the multiclass LLM attribution task, using the AI-generated portion of the test dataset and the final multiclass model. It calculates the corresponding performance metrics and generates comparative plots.

**Input and output:**

These scripts require the previously generated test block files and the corresponding final trained model. The evaluation results and plots are saved for subsequent analysis and comparison.

### Feature Permutation

This folder contains the scripts used to investigate the importance of individual features and groups of features in the ML models.

- `feature_importance_all_models.py`: Performs feature permutation to evaluate the contribution of individual features to model performance. By measuring the change in performance when feature values are shuffled, it provides an indication of their relative importance.
- `group_permutation_importance.py`: Performs permutation experiments on groups of features, allowing the contribution of related feature groups to be investigated collectively.

These experiments help identify which features contribute most to the classification tasks and provide additional insight into the models' behaviour.

### Grid Search

Contains the scripts developed for hyperparameter optimization through grid search. These experiments explore different hyperparameter configurations to identify suitable model settings for the respective classification tasks.

The available scripts are:

- `grid_mlp_binary.py`: Hyperparameter optimization for the MLP classifier in the binary classification task.
- `grid_xgb_binary.py`: Hyperparameter optimization for the XGBoost (XGB) classifier in the binary classification task.
- `grid_mlp_multiclass.py`: Hyperparameter optimization for the MLP classifier in the multiclass LLM attribution task.

The scripts evaluate the different configurations and record their respective performance, allowing the most suitable hyperparameters to be selected.

### Hybrid Texts

This folder contains the scripts used for the hybrid text experiments, conducted for both ML and DL approaches.

- `evaluate_hybrid_ml.py`: Processes input texts using the hybrid detection strategy with the ML models.
- `evaluate_hybrid_dl.py`: Processes input texts using the hybrid detection strategy with the DL models.

The scripts analyse the generated blocks and determine how many are classified as human-written or AI-generated, investigating the behaviour of the detection approaches when different text segments are analysed within the same document.

### ML vs DL

This folder contains the scripts developed to compare the computational performance of the ML and DL approaches for both classification tasks.

All models are evaluated using CPU-based inference to ensure a consistent comparison under the same hardware conditions.

The main scripts are:

- `compare_ml_vs_dl_binary.py`: Compares the final ML and DL models for the binary classification task.
- `compare_ml_vs_dl_multiclass.py`: Compares the final ML and DL models for the multiclass LLM attribution task.

The comparison considers several computational metrics, including inference time, processing throughput, model size, and peak memory consumption, among other relevant measurements.

Additionally, this folder contains the scripts used to generate bar plots, providing a visual comparison of the metrics obtained by the ML and DL models across both tasks.

### Models Metrics

This folder contains the scripts used to evaluate the different classifiers, including the final optimized models, for both classification tasks.

The scripts calculate a range of performance metrics to provide a comprehensive assessment of model performance. These include accuracy, precision, recall, F1-score, AUROC, and AUPRC, among others.

For the multiclass LLM attribution task, macro-averaged F1-score is also considered to account for class imbalance by assigning equal importance to each class.

The evaluation results are used to compare the different classifiers and assess their performance on the respective test sets.

### Random Seeds

This section contains the random seed configuration employed throughout the experiments to improve reproducibility and assess the stability of the models.

The following five random seeds are used for both the binary and multiclass classification tasks:

```python
SEEDS = [42, 123, 2024, 7, 99]
```

The models are evaluated across these different seeds, allowing the mean and standard deviation of the resulting performance metrics to be calculated.

### Stride

This folder contains the scripts used to evaluate the influence of different stride values on model performance.

Using the previously generated test blocks, the scripts evaluate the final trained models across the different stride configurations for both classification tasks.

Several metrics are calculated, including accuracy, F1-score, error rate, and the total number of generated blocks. This allows the impact of stride selection on both classification performance and the number of blocks processed to be analysed.

### Unseen Test

This folder contains the scripts developed for the unseen data experiments, which assess model performance on texts and language models not included in the original training dataset.

The scripts are divided into utility scripts and main evaluation scripts.

**Utility scripts:**

- `extract_features_unseen_data.py`: Extracts the required features from the 100 texts used in the unseen experiments for the binary classification task.
- `extractor_multiclass.py`: Extracts the required features for the multiclass LLM attribution task.
- `trim_human_text.py`: Preprocesses human-written texts by trimming and splitting them into blocks of 1000 words.

**Main evaluation scripts:**

- `evaluate_unseen_ml_bin.py`: Evaluates the 100 unseen texts using the final ML binary classification model.
- `evaluate_unseen_bert.py`: Evaluates the 100 unseen texts using the final DL binary classification model.
- `unseen_test_multiclass.py`: Evaluates 50 AI-generated texts produced by previously unseen LLMs using the final ML models.
- `evaluate_unseen_bert`: Evaluates the same unseen LLM-generated texts using the final DL models.

These experiments investigate the ability of the models to detect AI-generated content and attribute its origin when dealing with texts and language models not represented in the training dataset.

### Windowing Strategy Comparison

This folder contains the scripts used to compare two different windowing strategies: sequential windowing and overlapping windowing with a 50% overlap.

Both strategies use a fixed window size of 200 words and are evaluated for the binary classification and multiclass LLM attribution tasks.

The scripts assess the impact of the windowing strategy on model performance by evaluating the generated test blocks using the corresponding final trained models. This allows the results obtained with sequential and overlapping windows to be compared under the same window size.

## General Notes

- **Dataset requirements:** The scripts rely on the datasets and intermediate files generated during the AIDetx2 development process. Ensure that the required input files are available before execution.
- **File paths:** Input and output paths may need to be adjusted according to the local directory structure and the configuration specified within each script.
- **Execution time:** Feature extraction, block generation, and some evaluation experiments can require substantial processing time. Cluster execution is recommended for computationally intensive operations.
- **Reproducibility:** The experiments use predefined random seeds to improve reproducibility. However, differences in hardware, software versions, and execution environments may still affect certain results.
- **Output files:** Generated feature files, trained models, evaluation results, plots, and checkpoints are stored in the output directories specified by the respective scripts.
