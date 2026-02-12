"""
Central path configuration for ecg_reasoneval.
All paths are relative to ROOT_DIR. No user-specific absolute paths.

- Default: ROOT_DIR = repo root (from __file__). Safe for submission.
- Local override: create paths_config_local.py (gitignored) with your ROOT_DIR
  e.g. ROOT_DIR = Path("/home/.../ecg_reasoneval"). See paths_config_local.example.
"""

from pathlib import Path

ROOT_DIR = Path("your/path/to/ecg_reasoneval")


# ---------------------------------------------------------------------------
# Core paths (all relative to ROOT_DIR)
# ---------------------------------------------------------------------------
TSLM_LABELS = ROOT_DIR / "labels_withphysicianannotations.xlx"
EXPERIMENTS_OUT = ROOT_DIR / "experiments_out"
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"

# Baselines
BASELINE_DIR = ROOT_DIR / "src" / "ecg_reasoneval" / "baselines"
BASELINE_DATA = ROOT_DIR / "src" / "ecg_reasoneval" / "baselines" / "baselines_out"

# PTB-XL ECG records
PTBXL_RECORDS = DATA_RAW / "ptbxl" / "files" / "ptb-xl" / "1.0.3" / "records500"

# MIMIC-IV
MIMIC_ECG_ROOT = DATA_RAW / "mimic-iv-ecg"
MIMIC_ECG_PHYSIO = DATA_RAW / "physionet.org" / "files" / "mimic-iv-ecg" / "1.0"
WAVEFORM_NOTE_LINKS = MIMIC_ECG_PHYSIO / "waveform_note_links.csv"
# These notes are currently not publicly available due to physionet policy to ensure patient privacy.
# "The de-identified free-text notes from these ECG reports will be made available as part of the MIMIC-IV-Note module [5] at a later time. ""
# - https://physionet.org/content/mimic-iv-ecg/1.0/
MIMIC_NOTE_ECG_PROCESSED = DATA_PROCESSED / "mimic-iv-note-ecg_processed.csv"
MIMIC_FILTERED_MAPPING = DATA_PROCESSED / "mimic-iv-note-ecg_processed_filtered_mappingdict.json"
MIMIC_FILTERED_CSV = DATA_PROCESSED / "mimic-iv-note-ecg_processed_filtered.csv"

# Diagnosis DBs
DIAGNOSIS_DB_GPT_CLAUDE = ROOT_DIR / "deduction_db.json"

# ECG-QA paraphrased test (baselines)
ECGQA_PARAPHRASED_TEST = DATA_PROCESSED / "ecgqa" / "paraphrased" / "test"

# Deduction2
DEDUCTION2_DIR = ROOT_DIR / "src" / "ecg_reasoneval" / "deduction2"


def path_for_exp(name: str) -> Path:
    """Experiment output directory for a given config name."""
    return EXPERIMENTS_OUT / name
