# Advanced NLP Assignment 2

This repository contains the notebook, reports, and artifacts for fine-tuning GPT-2 Small on the AG News dataset followed by multiple quantization experiments. The work satisfies the deliverables outlined in the assignment brief.

## Repository Layout

- `src/main.ipynb` – End-to-end notebook covering setup, training, evaluation, quantization, and inference.
- `src/values.json` – Serialized metrics captured from the evaluation pipeline.
- `src/images/` – Confusion matrix visualizations (temporary; used for report generation, can be removed for final submission if desired).                      
  - `1.png`: Baseline (FP32)
  - `2.png`: INT8 Scratch (custom PTQ)
  - `3.png`: INT8 bitsandbytes
  - `4.png`: NF4 bitsandbytes
- `report1.pdf` – Task 1 write-up on evaluation metrics.
- `report2.pdf` – Task 2 report with embedded confusion matrices and comprehensive experimental analysis.

## Environment

Experiments were executed on Google Colab using an NVIDIA T4 GPU (16 GB VRAM). To reproduce locally, create a virtual environment and install dependencies:

```bash
cd /home/deepu/Documents/ass2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** A `requirements.txt` file is not included because Colab provides the necessary packages (PyTorch, Transformers, Datasets, Accelerate, bitsandbytes, scikit-learn, matplotlib, seaborn, pandas, rich, evaluate). Install matching versions as needed.

## Running the Notebook

1. Open `src/main.ipynb` in Jupyter or Google Colab.
2. Execute cells sequentially. Training is gated by the `RUN_TRAINING` flag to avoid unintentional reruns.
3. Evaluation cells populate `src/values.json`, generate confusion matrices in `src/images/`, and display inference summaries.

## Reports

- **Report 1** synthesizes theoretical insights for ROUGE, BLEU, BERTScore, reference-free metrics, and proposes a novel Context-Aware Support Coverage (CASC) metric.
- **Report 2** documents the GPT-2 Small fine-tuning baseline, custom INT8 PTQ implementation, bitsandbytes experiments, comparative metrics, qualitative inference analysis, and conclusions.

### Regenerate Report 2

To re-generate `report2.pdf` from `src/values.json` (and optionally embed confusion matrices if the PNGs exist):

```bash
cd /home/deepu/Documents/ass2
source .venv/bin/activate  # if not already active
python src/generate_report2.py
```

Optional figures (skipped if not present):
- `src/images/1.png` (Baseline FP32)
- `src/images/2.png` (INT8 Scratch)
- `src/images/3.png` (INT8 bitsandbytes)
- `src/images/4.png` (NF4 bitsandbytes)

## Reproducing Metrics

With the notebook executed:

- Metrics table is exported to `src/values.json`.
- Confusion matrices for each model are saved to `src/images/`.
- Inference samples for representative texts appear within the notebook output cells.

## Packaging for Submission

Zip the repository contents after confirming the reports and artifacts are present:

```bash
cd /home/deepu/Documents/ass2
zip -r assignment2_submission.zip report1.pdf report2.pdf README.md src
```

Submit `assignment2_submission.zip` per the course instructions.
