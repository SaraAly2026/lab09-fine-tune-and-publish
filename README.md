# Lakeshore Ticket Sorter: fine-tuning against a baseline

**Model:** https://huggingface.co/SaraAly/lakeshore-ticket-sorter

**Space: none, fallback used**

## What it does

This project classifies bike rental customer support messages into four categories:

- billing
- bike_fault
- station
- account

It compares traditional machine learning baselines with a pretrained DistilBERT model and provides a Gradio interface that displays prediction scores for all four categories.

## How to run it

Create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate lab09-fine-tune-and-publish
```

Run the experiments:

```bash
python run_experiments.py
python summarize_results.py
```

Train and evaluate the selected final model:

```bash
python final_evaluation.py
python baseline_final_evaluation.py
```

Run the Gradio application using the published Hugging Face model in PowerShell:

```powershell
$env:MODEL = "SaraAly/lakeshore-ticket-sorter"
python app.py
```

Open http://127.0.0.1:7860 in a browser.

## Data and split

The dataset contains 1,200 synthetic customer support messages generated using `tickets_data.py`.

A fixed stratified split is used:

| Dataset | Percentage | Messages |
|---|---:|---:|
| Training | 60% | 720 |
| Validation | 20% | 240 |
| Test | 20% | 240 |

- Split seed: 42
- Training sample sizes: 50, 100, and 300
- Experiment seeds: 42, 123, and 2026

The same validation set is used across experiments. Training samples are selected using stratified sampling.

## Methods

Four approaches are compared:

| Method | Description |
|---|---|
| Majority baseline | Predicts the most frequent training label |
| TF-IDF | TF-IDF with logistic regression |
| Head-only | DistilBERT with the pretrained encoder frozen |
| Full fine-tuning | All DistilBERT model parameters are trainable |

The DistilBERT variants are trained for 10 epochs.

- Head-only learning rate: 0.001
- Full fine-tuning learning rate: 0.00005

The selected final model uses full fine-tuning with 300 training examples and seed 42.

## Results

### Mean validation accuracy

| Model | 50 examples | 100 examples | 300 examples |
|---|---:|---:|---:|
| Majority | 28.75% | 28.75% | 28.75% |
| TF-IDF | 67.64% | 77.78% | 86.11% |
| Head-only | 66.53% | 78.19% | 83.33% |
| Full fine-tuning | 81.11% | 86.53% | 90.69% |

### Final test results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Majority | 29.17% | 11.29% |
| TF-IDF | 82.92% | 82.86% |
| Full fine-tuning | 90.42% | 90.33% |

### Learning curves

![Validation accuracy](reports/learning_curve_accuracy.png)

![Validation macro F1](reports/learning_curve_macro_f1.png)

Detailed experiment results, epoch logs, predictions, and classification reports are available in the `reports/` directory.

Further analysis and recommendations are provided in [REPORT.md](REPORT.md).

## Your own 40 messages

An additional dataset of 40 independently written messages was created, with 10 messages per category.

The final model achieved:

- Accuracy: 75%
- Macro F1: approximately 74%
- Correct predictions: 30 out of 40

These results show that performance decreases when the model encounters unfamiliar message patterns.

The predictions and error analysis are available in the `reports/` directory.

## Publishing

The final model and model card are publicly available on Hugging Face:

https://huggingface.co/SaraAly/lakeshore-ticket-sorter

A free ZeroGPU Space could not be created because Hugging Face displayed a ZeroGPU Spaces limit message. Therefore, the fallback option was used.

The Gradio application was successfully run locally using the published Hugging Face model.

The demonstration video shows predictions for all four categories and empty-input validation.

[Demonstration video](reports/demo.mp4)

The model was uploaded using the Hugging Face CLI:

```bash
hf auth login
hf upload SaraAly/lakeshore-ticket-sorter ./model .
```

The model card was created directly on Hugging Face.
The local model can be recreated by running
`python final_evaluation.py`.

## Tests

Run the automated tests and code quality checks:

```bash
pytest -q
ruff check .
ruff format --check .
```

## Limitations

- The training dataset is synthetic and may not represent real customer messages.
- Ambiguous messages may be assigned to an incorrect category.
- Performance on independently written messages is lower than on the synthetic test set.
- The model should be evaluated on real customer support messages before production deployment.