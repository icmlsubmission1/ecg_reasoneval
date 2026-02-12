# ecg_reasoneval

Anonymous code release for the paper "How Well Do Multimodal Models Reason on ECG Signals?"
See paper for the full method description, including the
Perception and Deduction verification pipeline.

## Overview
This repo implements a two-part evaluation of ECG reasoning traces:
- **Perception** checks whether reasoning statements are grounded in the ECG signal.
- **Deduction** checks whether reasoning aligns with clinical criteria using a
  retrieval-based lookup against a structured knowledge database.

The codebase is organized around datasets, experiments, and evaluation
components, with a shared path configuration in `src/ecg_reasoneval/paths_config.py`.

## Artifacts
These artifacts is a core contribution of our work and are referenced by the code:
- `deduction_db.json`: Structured clinical criteria used for the Deduction phase scraped and preprocessed from Wikipedia, ECGPedia, LITFL, and WikiEM
- `labels_withphysicianannotations.xlsx`: Physician A,B,C annotations used to define diagnostic criteria of labels, as well as various label mappings used.

All paths are configured in `src/ecg_reasoneval/paths_config.py`.

## Repository Layout
- `src/ecg_reasoneval/perception1/`: Perception verification pipeline.
- `src/ecg_reasoneval/deduction2/`: Deduction verification pipeline.
- `src/ecg_reasoneval/datasets/`: Dataset wrappers and loaders.
- `src/ecg_reasoneval/experiments/`: Experiment configurations.
- `src/ecg_reasoneval/baselines/`: Baseline scripts and outputs.

## Setup
Create a conda environment from `env.yml`, then install the package in editable mode:
```bash
conda env create -f env.yml
conda activate ecg_reasoneval
pip install -e .
```

### MIMIC-IV-ECG Raw Data
Download the MIMIC-IV-ECG dataset from PhysioNet and place it under `data/raw`
```bash
wget -r -N -c -np -P data/raw https://physionet.org/files/mimic-iv-ecg/1.0/
```
Source: [https://physionet.org/content/mimic-iv-ecg/1.0/](https://physionet.org/content/mimic-iv-ecg/1.0/)

### PTB-XL Raw Data
Download PTB-XL from PhysioNet and place it under `data/raw`
```bash
wget -r -N -c -np -P data/raw https://physionet.org/files/ptb-xl/1.0.3/
```
Source: [https://physionet.org/content/ptb-xl/1.0.3/](https://physionet.org/content/ptb-xl/1.0.3/)


## API Keys
In order to run the models that require external APIs, add your keys to
`src/ecg_reasoneval/utils/APIkeys.py`. This file defines placeholders for
`GEMINI_API_KEY`, `OPENAI_API_KEY`, and `CLAUDE_API_KEY`.

## Running Experiments
Example:
```bash
python run_exp.py
```
Experiment configs are defined in `src/ecg_reasoneval/experiments/`.

## Anonymity Notice
This README intentionally omits identifying information. Please keep any local
paths or credentials out of commits, and use the configurable paths in
`src/ecg_reasoneval/paths_config.py` for environment-specific settings.