import ast
import glob
import json
import re
import os
import wfdb
import pandas as pd
from ecg_reasoneval.datasets.Base_Dataset import Base_Dataset
from ecg_reasoneval.paths_config import (
    TSLM_LABELS,
    ECG_PATHS_TXT,
    WAVEFORM_NOTE_LINKS,
    MIMIC_NOTE_ECG_PROCESSED,
    MIMIC_ECG_ROOT,
    ROOT_DIR,
    BASELINE_DATA,
    DATA_PROCESSED,
    ECGQA_PARAPHRASED_TEST,
    MIMIC_FILTERED_CSV,
)
import pickle
from typing import Literal


def _normalize_label(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item).strip().lower() for item in value if str(item).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = ast.literal_eval(stripped)
            except (ValueError, SyntaxError):
                parsed = stripped
            if isinstance(parsed, (list, tuple)):
                return [str(item).strip().lower() for item in parsed if str(item).strip()]
        return [stripped.lower()] if stripped else []
    normalized = str(value).strip().lower()
    return [normalized] if normalized else []

class Claude_MIMICIV_Dataset(Base_Dataset):
    """Dataset returning ECG signals in (channels, samples) order."""
    def __init__(self, data_path):
        super().__init__()
 
        with open(data_path, "r") as f:
            self.test_data = json.load(f)

        self.ecg_channels = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        self.sampling_frequency = 500

        df = pd.read_excel(str(TSLM_LABELS))
        self.mapping_dict = {}
        for _, row in df.iterrows():
            tslm_eval = row.get("tslm_eval")
            if pd.isna(tslm_eval):
                continue
            tslm_eval_norm = str(tslm_eval)
            for col in ["PTB-XL", "ECG-QA", "OpenTSLM", "mimic"]:
                source = row.get(col)
                if pd.isna(source):
                    continue
                source_norm = str(source)
                if source_norm:
                    self.mapping_dict[source_norm] = [tslm_eval_norm]
                    self.mapping_dict[source_norm.lower()] = [tslm_eval_norm]
        self.eval_columns = df["mimic"].dropna().unique()

    def __len__(self):
        return len(self.test_data)

    def _get_sample(self, idx):
        sample_dict = self.test_data[idx]

        ecg_reasoningtrace = sample_dict["reasoning"]
        ecg_reasonningtrace_censored = self.censor_diagnosis(ecg_reasoningtrace, target_phrase=sample_dict["prediction"])

        ecg_path = sample_dict["waveform_path"]
        normalized_path = os.path.normpath(ecg_path)
        path_parts = normalized_path.split(os.sep)
        try:
            data_index = path_parts.index("data")
            relative_path = os.path.join(*path_parts[data_index:])
        except ValueError:
            relative_path = normalized_path.lstrip(os.sep)
        ecg_path = os.path.join(str(ROOT_DIR), relative_path)
        signals, _ = wfdb.rdsamp(ecg_path)
        ecg_signal = signals.transpose((1,0))
        with open(os.path.join(os.path.dirname(ecg_path), "ecg_features_dict.pkl"), "rb") as f:
            ecg_features_dict = pickle.load(f)

        return_dict = {
                    "ecg_reasoningtrace": ecg_reasoningtrace,
                    "ecg_signal": ecg_signal,
                    "ecg_reasoningtrace_censored": ecg_reasonningtrace_censored,
                    "prediction": sample_dict["prediction"],
                    "target": sample_dict["target"].lower(),
                    "waveform_path": ecg_path,
                    "ecg_features_dict": ecg_features_dict,
                    }
        
        return return_dict




class OpenTSLM_ECGQA_Dataset(Base_Dataset):
    """Dataset returning ECG signals in (channels, samples) order."""
    def __init__(self, subset: Literal["form", "rhythm", "diag"] = "form"):
        super().__init__()
        subset_to_file = {
            "form": "ecgqa_test_form_llama-3.2-3b-ecg-flamingo.json",
            "rhythm": "ecgqa_test_rhythm_llama-3.2-3b-ecg-flamingo.json",
            "diag": "ecgqa_test_diag_llama-3.2-3b-ecg-flamingo.json",
        }
        if subset not in subset_to_file:
            raise ValueError(f"subset must be one of {list(subset_to_file.keys())}, got {subset!r}")
        file_path = os.path.expanduser(
            f"{str(BASELINE_DATA)}/opentslm/ecgqa/{subset_to_file[subset]}"
        )
        with open(file_path, "r") as f:
            self.test_data = json.load(f)

        self.ecg_channels = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        self.sampling_frequency = 500

        df = pd.read_excel(str(TSLM_LABELS))
        self.mapping_dict = {}
        for _, row in df.iterrows():
            tslm_eval = row.get("tslm_eval")
            if pd.isna(tslm_eval):
                continue
            tslm_eval_norm = str(tslm_eval)
            for col in ["PTB-XL", "ECG-QA", "OpenTSLM", "mimic"]:
                source = row.get(col)
                if pd.isna(source):
                    continue
                source_norm = str(source)
                if source_norm:
                    self.mapping_dict[source_norm] = [tslm_eval_norm]
                    self.mapping_dict[source_norm.lower()] = [tslm_eval_norm]

    def __len__(self):
        return len(self.test_data)

    def _get_sample(self, idx):
        sample_dict = self.test_data[idx]

        ecg_reasoningtrace = (
            sample_dict.get("model_output")
            or sample_dict.get("Generated")
            or sample_dict.get("generated")
            or ""
        )
        match = re.search(r"Answer:\s*([^.]+)", ecg_reasoningtrace, re.IGNORECASE)
        parsed_answer = match.group(1).strip() if match else ""
        prediction = parsed_answer.strip().lower() if parsed_answer else "No answer found"
        ecg_reasonningtrace_censored = self.censor_diagnosis(
            ecg_reasoningtrace, target_phrase=prediction
        )

        ecg_id = sample_dict["ecg_id"]
        ecg_path = self.build_ecg_path(ecg_id)
        ecg_path = os.path.splitext(ecg_path)[0]
        signals, _ = wfdb.rdsamp(ecg_path)
        ecg_signal = signals.transpose((1,0))
        features_path = f"{ecg_path}_features_dict.pkl"
        with open(features_path, "rb") as f:
            ecg_features_dict = pickle.load(f)

        gold_answer = sample_dict.get("gold_answer") or sample_dict.get("gold") or ""
        gold_normalized = gold_answer.strip().lower() if gold_answer else ""
        return_dict = {
                    "ecg_reasoningtrace": ecg_reasoningtrace,
                    "ecg_signal": ecg_signal,
                    "ecg_reasoningtrace_censored": ecg_reasonningtrace_censored,
                    "prediction": prediction,
                    "target": _normalize_label(gold_normalized),
                    "waveform_path": ecg_path,
                    "ecg_features_dict": ecg_features_dict,
                    }
        
        return return_dict


class Claude_ECGQA_Dataset(Base_Dataset):
    """Dataset returning ECG signals in (channels, samples) order."""
    def __init__(
        self,
        data_path: str,
        subset: Literal["form", "rhythm", "diag"] = "form",
    ):
        super().__init__()
        subset_to_id = {"form": 11, "rhythm": 10, "diag": 8}
        if subset not in subset_to_id:
            raise ValueError(f"subset must be one of {list(subset_to_id.keys())}, got {subset!r}")

        with open(data_path, "r") as f:
            self.test_data = json.load(f)

        subset_id = subset_to_id[subset]
        self.test_data = [
            sample for sample in self.test_data
            if sample.get("template_id") == subset_id or "template_id" not in sample
        ]

        self.ecg_channels = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        self.sampling_frequency = 500

        df = pd.read_excel(str(TSLM_LABELS))
        self.mapping_dict = {}
        for _, row in df.iterrows():
            tslm_eval = row.get("tslm_eval")
            if pd.isna(tslm_eval):
                continue
            tslm_eval_norm = str(tslm_eval)
            for col in ["PTB-XL", "ECG-QA", "OpenTSLM", "mimic"]:
                source = row.get(col)
                if pd.isna(source):
                    continue
                source_norm = str(source)
                if source_norm:
                    self.mapping_dict[source_norm] = [tslm_eval_norm]
                    self.mapping_dict[source_norm.lower()] = [tslm_eval_norm]

    def __len__(self):
        return len(self.test_data)

    def _get_sample(self, idx):
        sample_dict = self.test_data[idx]

        ecg_reasoningtrace = (
            sample_dict.get("reasoning")
            or sample_dict.get("llm_reasoning")
            or sample_dict.get("raw_response")
            or sample_dict.get("llm_raw_response", "")
        )
        prediction = sample_dict.get("prediction") or sample_dict.get("llm_answer", "No answer found")
        ecg_reasonningtrace_censored = self.censor_diagnosis(ecg_reasoningtrace, target_phrase=prediction)

        ecg_path = sample_dict["waveform_path"]
        normalized_path = os.path.normpath(ecg_path)
        path_parts = normalized_path.split(os.sep)
        try:
            data_index = path_parts.index("data")
            relative_path = os.path.join(*path_parts[data_index:])
        except ValueError:
            relative_path = normalized_path.lstrip(os.sep)
        ecg_path = os.path.join(str(ROOT_DIR), relative_path)
        ecg_path = os.path.splitext(ecg_path)[0]
        signals, _ = wfdb.rdsamp(ecg_path)
        ecg_signal = signals.transpose((1,0))
        features_path = f"{ecg_path}_features_dict.pkl"
        with open(features_path, "rb") as f:
            ecg_features_dict = pickle.load(f)

        return_dict = {
            "ecg_reasoningtrace": ecg_reasoningtrace,
            "ecg_signal": ecg_signal,
            "ecg_reasoningtrace_censored": ecg_reasonningtrace_censored,
            "prediction": prediction,
            "target": _normalize_label(sample_dict.get("target")),
            "waveform_path": ecg_path,
            "ecg_features_dict": ecg_features_dict,
        }

        return return_dict

        
class MIMICIV_Dataset(Base_Dataset):
    """Dataset returning ECG signals in (channels, samples) order."""
    def __init__(self, type: Literal["val", "test"] = "val"):
        super().__init__()
        
        # 1. Load Metadata Dataframes
        with open(MIMIC_NOTE_ECG_PROCESSED, "r") as f:
            notes = pd.read_csv(f)

        ecg_note_link = pd.read_csv(str(WAVEFORM_NOTE_LINKS))
        
        # 2. Prepare storage for metadata only (No heavy signals here)
        self.samples = []

        # 3. Load ECG paths and select split
        with open(ECG_PATHS_TXT, "r") as f:
            ecg_paths = f.read().splitlines()

        if type == "val":
            selected_ecg_paths = ecg_paths[:100]
        else:
            selected_ecg_paths = ecg_paths[100:]

        notes_by_id = notes.set_index("note_id")

        for raw_path in selected_ecg_paths:
            full_path = str(ROOT_DIR / raw_path) if not os.path.isabs(raw_path) else raw_path
            # Match waveform_path like "files/p1546/.../41881105"
            waveform_rel_path = "files/" + full_path.split("/files/", 1)[1]

            ecg_note_link_match = ecg_note_link[ecg_note_link["waveform_path"] == waveform_rel_path]
            # if ecg_note_link_match.empty:
            #     continue

            ecg_note_link_i = ecg_note_link_match.iloc[0]
            # if ecg_note_link_i["note_id"] not in notes_by_id.index:
            #     continue

            note_row = notes_by_id.loc[ecg_note_link_i["note_id"]]

            # Store only the paths and metadata strings
            self.samples.append({
                "waveform_path": full_path,
                "note_text": note_row["cleaned_text"],
                "note_id": ecg_note_link_i["note_id"],
                "study_id": ecg_note_link_i["study_id"]
            })

        self.ecg_channels = ['I', 'II', 'III', 'aVR', 'aVF', 'aVL', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        self.sampling_frequency = 500

    def __len__(self):
        return len(self.samples)

    def _get_sample(self, idx):
        # Retrieve metadata for this index
        sample_meta = self.samples[idx]

        # --- LOAD ON THE FLY ---
        # Load the heavy signal only when requested
        signal, _ = wfdb.rdsamp(sample_meta["waveform_path"])
        ecg_signal = signal.transpose((1,0)) # (Length, Channels) -> (Channels, Length)

        # ecg_features_df = pd.read_pickle(os.path.join(os.path.dirname(sample_meta["waveform_path"]), "ecg_features_df.pkl"))
        with open(os.path.join(os.path.dirname(sample_meta["waveform_path"]), "ecg_features_dict.pkl"), "rb") as f:
            ecg_features_dict = pickle.load(f)

        # -----------------------

        ecg_reasoningtrace = sample_meta["note_text"]
        ecg_reasoningtrace_antonym = self.flip_antonyms(ecg_reasoningtrace)
        
        return_dict = {
            "ecg_reasoningtrace": ecg_reasoningtrace,
            "ecg_signal": ecg_signal,
            "ecg_reasoningtrace_censored": ecg_reasoningtrace,
            "ecg_reasoningtrace_antonym": ecg_reasoningtrace_antonym,
            "ecg_features_dict": ecg_features_dict,
            "answer": None,
            "note_path": sample_meta["note_id"],
            "study_id": sample_meta["study_id"],
            "ecg_path": sample_meta["waveform_path"],
        }
        
        return return_dict

class OpenTSLM_MIMICIV_Dataset(Base_Dataset):
    """Dataset returning ECG signals in (channels, samples) order."""
    def __init__(self, data_path: str = str(BASELINE_DATA / "opentslm" / "mimiciv_eval" / "mimic-iv-note-ecg-processed-filtered-test_llama-3.2-3b-ecg-flamingo_prompt1.jsonl")):
        super().__init__()

        if data_path.endswith(".jsonl"):
            with open(data_path, "r") as f:
                self.test_data = [json.loads(line) for line in f if line.strip()]
        else:
            with open(data_path, "r") as f:
                self.test_data = json.load(f)

        self.ecg_channels = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        self.sampling_frequency = 500

        df = pd.read_excel(str(TSLM_LABELS))
        self.mapping_dict = {}
        for _, row in df.iterrows():
            tslm_eval = row.get("tslm_eval")
            if pd.isna(tslm_eval):
                continue
            tslm_eval_norm = str(tslm_eval)
            for col in ["PTB-XL", "ECG-QA", "OpenTSLM", "mimic"]:
                source = row.get(col)
                if pd.isna(source):
                    continue
                source_norm = str(source)
                if source_norm:
                    self.mapping_dict[source_norm] = [tslm_eval_norm]
                    self.mapping_dict[source_norm.lower()] = [tslm_eval_norm]
        self.eval_columns = df["mimic"].dropna().unique()
        diagnosis_path = os.path.expanduser(
            str(DATA_PROCESSED / "mimic-iv-note-ecg_processed_filtered.csv")
        )
        diagnosis_df = pd.read_csv(diagnosis_path)
        diagnosis_df = diagnosis_df.dropna(subset=["waveform_path", "diagnosis"])
        self.diagnosis_by_waveform = dict(
            zip(diagnosis_df["waveform_path"], diagnosis_df["diagnosis"])
        )

    def __len__(self):
        return len(self.test_data)

    def _get_sample(self, idx):
        sample_dict = self.test_data[idx]

        ecg_reasoningtrace = sample_dict.get("generated") or sample_dict.get("model_output") or ""
        answer_match = re.search(r"Answer:\s*([^\.\n]+)", ecg_reasoningtrace, re.IGNORECASE)
        prediction = answer_match.group(1).strip() if answer_match else "No answer found"
        ecg_reasonningtrace_censored = self.censor_diagnosis(ecg_reasoningtrace, target_phrase=prediction)

        ecg_path = sample_dict["ecg_path"]
        if not os.path.isabs(ecg_path):
            normalized_path = os.path.normpath(ecg_path)
            path_parts = normalized_path.split(os.sep)
            if "files" in path_parts:
                relative_path = os.path.join(*path_parts[path_parts.index("files"):])
            else:
                relative_path = normalized_path.lstrip(os.sep)
            ecg_path = os.path.join(
                str(MIMIC_ECG_ROOT),
                relative_path
            )
        signals, _ = wfdb.rdsamp(ecg_path)
        ecg_signal = signals.transpose((1,0))
        with open(os.path.join(os.path.dirname(ecg_path), "ecg_features_dict.pkl"), "rb") as f:
            ecg_features_dict = pickle.load(f)

        normalized_lookup_path = os.path.normpath(sample_dict["ecg_path"])
        path_parts = normalized_lookup_path.split(os.sep)
        if "files" in path_parts:
            waveform_key = os.path.join(*path_parts[path_parts.index("files"):])
        else:
            waveform_key = normalized_lookup_path.lstrip(os.sep)
        return {
            "ecg_reasoningtrace": ecg_reasoningtrace,
            "ecg_signal": ecg_signal,
            "ecg_reasoningtrace_censored": ecg_reasonningtrace_censored,
            "prediction": prediction,
            "target": _normalize_label(
                self.diagnosis_by_waveform.get(waveform_key)
            ),
            "waveform_path": ecg_path,
            "ecg_features_dict": ecg_features_dict,
        }



class QoqMed_MIMIC_Dataset(Base_Dataset):
    def __init__(self):
        super().__init__()

        self.MIMIC_ECG_PATH = str(MIMIC_ECG_ROOT)

        self.ecg_channels = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2"]
        self.sampling_frequency = 500

        # Getting the file list
        self.csv_data = self.load_file_list()

        # Loading the raw MIMIC data into memory
        self.raw_mimic_data = self.load_raw_mimic_data(self.csv_data)

        # Loading the reasoning data
        self.reasoning_data = self.load_reasoning_data()

        # Mapping
        df = pd.read_excel(str(TSLM_LABELS))
        self.mapping_dict = {}
        for _, row in df.iterrows():
            tslm_eval = row.get("tslm_eval")
            if pd.isna(tslm_eval):
                continue
            tslm_eval_norm = str(tslm_eval)
            for col in ["PTB-XL", "ECG-QA", "QoqMed", "mimic"]:
                source = row.get(col)
                if pd.isna(source):
                    continue
                source_norm = str(source)
                if source_norm:
                    self.mapping_dict[source_norm] = [tslm_eval_norm]
                    self.mapping_dict[source_norm.lower()] = [tslm_eval_norm]

    def __len__(self):
        return len(self.raw_mimic_data)

    # Loading the file list
    def load_file_list(self):
        csv_data = pd.read_csv(str(MIMIC_FILTERED_CSV))

        # Adding the local path to the file list
        csv_data["full_path"] = csv_data["waveform_path"].apply(
            lambda x: os.path.join(self.MIMIC_ECG_PATH, x)
        )

        return csv_data

    def load_raw_mimic_data(self, file_list):
        """Load and prep the raw MIMIC data."""
        # Creating a loop and fetching the data for each sample
        data = []
        for idx, row in file_list.iterrows():
            full_path = row["full_path"]
            waveform_path = row["waveform_path"]
            ecg_path = os.path.join(full_path)
            ecg_data = self.load_ecg_data(ecg_path)
            data.append(
                {
                    "ecg_data": ecg_data,
                    "ecg_path": full_path,
                    "waveform_path": waveform_path,
                }
            )

        return data

    def load_reasoning_data(self):
        reasoning_folder = BASELINE_DATA / "qoqmed"
        all_responses = pd.read_pickle(
            os.path.join(reasoning_folder, "all_responses_mimic_2048.pkl")
        )

        return all_responses

    def load_ecg_data(self, ecg_path):
        """Load the ECG data from the path."""
        record = wfdb.rdrecord(ecg_path)

        # Find the indices of the required leads in the record
        lead_indices = [record.sig_name.index(lead) for lead in self.ecg_channels]

        # TODO: look at how better to take the 2500 samples
        ecg_data = record.p_signal[:2500, lead_indices].T

        return ecg_data

    def normalize_multichannel_sample(self, sample):
        """
        Normalize a multichannel time series (e.g., 8-channel ECG) using numpy.
        sample: np.ndarray of shape (channels, time_steps) = (8, 2500)
        Returns: np.ndarray of same shape, normalized per channel.
        """
        import numpy as np

        mean = np.mean(sample, axis=1, keepdims=True)  # shape: (8, 1)
        std = np.std(sample, axis=1, keepdims=True)  # shape: (8, 1)
        std[std == 0] = 1  # avoid divide-by-zero
        return (sample - mean) / std

    def _get_sample(self, idx):
        # filename = self.raw_ptbxl_data[idx]["ecg_path"]
        ecg_data = self.raw_mimic_data[idx]["ecg_data"]
        ecg_data = self.normalize_multichannel_sample(ecg_data)

        ecg_path = self.raw_mimic_data[idx]["ecg_path"]
        waveform_path = self.raw_mimic_data[idx]["waveform_path"]

        all_reasoning_data = self.reasoning_data[waveform_path]
        llm_reasoning = all_reasoning_data["llm_reasoning"]
        llm_answer = all_reasoning_data["llm_answer"]
        gt_answer = all_reasoning_data["gt_answer"]

        if llm_reasoning is None:
            llm_reasoning = "No reasoning found"
            llm_answer = "No answer found"

        if llm_answer is not None:
            ecg_reasonningtrace_censored = self.censor_diagnosis(
                llm_reasoning, target_phrase=llm_answer
            )
        else:
            ecg_reasonningtrace_censored = llm_reasoning

        with open(
            os.path.join(os.path.dirname(ecg_path), "ecg_features_dict.pkl"), "rb"
        ) as f:
            ecg_features_dict = pickle.load(f)

        return_dict = {
            "ecg_reasoningtrace": llm_reasoning,
            "ecg_signal": ecg_data,
            "ecg_reasoningtrace_censored": ecg_reasonningtrace_censored,
            "waveform_path": waveform_path,
            "target": [gt_answer.lower()],
            "prediction": [llm_answer.lower()],
            "full_path": ecg_path,
            "ecg_features_dict": ecg_features_dict,
        }

        return return_dict


class QoqMed_ECGQA_Dataset(Base_Dataset):
    def __init__(self, subset="form"):
        super().__init__()
        subset_to_id = {"form": 11, "rhythm": 10, "diag": 8}
        if subset not in subset_to_id:
            raise ValueError(
                f"Unknown subset_name '{subset}'. "
                f"Expected one of: {', '.join(sorted(subset_to_id.keys()))}."
            )
        self.TEMPLATE_ID = subset_to_id[subset]

        # The location and stuff of the raw PTB-XL data
        self.file_list = str(ECGQA_PARAPHRASED_TEST / "*.json")

        # Loading the raw PTB-XL data into memory
        self.raw_ptbxl_data = self.load_raw_ptbxl_data(self.file_list)

        # Loading the reasoning data
        self.reasoning_data = self.load_reasoning_data()

        # Mapping
        df = pd.read_excel(str(TSLM_LABELS))
        self.mapping_dict = {}
        for _, row in df.iterrows():
            tslm_eval = row.get("tslm_eval")
            if pd.isna(tslm_eval):
                continue
            tslm_eval_norm = str(tslm_eval)
            for col in ["PTB-XL", "ECG-QA", "QoqMed", "mimic"]:
                source = row.get(col)
                if pd.isna(source):
                    continue
                source_norm = str(source)
                if source_norm:
                    self.mapping_dict[source_norm] = [tslm_eval_norm]
                    self.mapping_dict[source_norm.lower()] = [tslm_eval_norm]

        self.ecg_channels = [
            "I",
            "II",
            "III",
            "AVR",
            "AVL",
            "AVF",
            "V1",
            "V2",
            # "V3",
            # "V4",
            # "V5",
            # "V6",
        ]
        self.sampling_frequency = 500

    def __len__(self):
        return len(self.raw_ptbxl_data)

    def load_raw_ptbxl_data(self, file_list):
        """Load and prepare the raw PTB-XL data."""
        data = []
        for fname in sorted(glob.glob(self.file_list)):
            with open(fname, "r") as f:
                data.extend(json.load(f))

        print(f"Total data items: {len(data)}")

        # Convert the list of dicts to a DataFrame
        df = pd.DataFrame(data)
        if df["sample_id"].is_unique:
            df.set_index("sample_id", inplace=True)

        # NOTE: Keeping only the templates we need; hard coding here!
        # Form: 11, Rhythm: 10, Diag: 8
        sub_df = df[df["template_id"].isin([self.TEMPLATE_ID])].reset_index()
        print(f"Filtered data shape: {sub_df.shape}")

        # Creating a loop and fetching the data for each sample
        data = []
        for _, row in sub_df.iterrows():
            sample_id = row["sample_id"]
            raw_ecg_path = row["ecg_path"][0] if isinstance(row["ecg_path"], (list, tuple)) else row["ecg_path"]
            normalized_path = os.path.normpath(raw_ecg_path)
            path_parts = normalized_path.split(os.sep)
            if not os.path.isabs(normalized_path):
                ecg_path = os.path.join(str(ROOT_DIR), normalized_path)
            elif "data" in path_parts:
                relative_path = os.path.join(*path_parts[path_parts.index("data"):])
                ecg_path = os.path.join(str(ROOT_DIR), relative_path)
            else:
                ecg_path = normalized_path
            ecg_data = self.load_ecg_data(ecg_path)
            data.append(
                {
                    "sample_id": sample_id,
                    "ecg_data": ecg_data,
                    "ecg_path": ecg_path,
                }
            )

        return data

    def load_reasoning_data(self):
        reasoning_folder = BASELINE_DATA / "qoqmed" / "final"
        all_responses = pd.read_pickle(
            os.path.join(
                reasoning_folder, f"all_responses_ecgqa_{self.TEMPLATE_ID}_2048.pkl"
            )
        )

        return all_responses

    def load_ecg_data(self, ecg_path):
        """Load the ECG data from the path."""
        record = wfdb.rdrecord(ecg_path)

        # Define the standard lead list in the required order
        required_leads = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2"]

        # Find the indices of the required leads in the record
        lead_indices = [record.sig_name.index(lead) for lead in required_leads]

        # TODO: look at how better to take the 2500 samples
        ecg_data = record.p_signal[:2500, lead_indices].T

        return ecg_data

    def _resolve_reasoning_key(self, sample_id):
        """Map sample_id to a key in self.reasoning_data."""
        return int(sample_id)

    def normalize_multichannel_sample(self, sample):
        """
        Normalize a multichannel time series (e.g., 8-channel ECG) using numpy.
        sample: np.ndarray of shape (channels, time_steps) = (8, 2500)
        Returns: np.ndarray of same shape, normalized per channel.
        """
        import numpy as np

        mean = np.mean(sample, axis=1, keepdims=True)  # shape: (8, 1)
        std = np.std(sample, axis=1, keepdims=True)  # shape: (8, 1)
        std[std == 0] = 1  # avoid divide-by-zero
        return (sample - mean) / std
        
    def _get_sample(self, idx):
        ecg_data = self.normalize_multichannel_sample(
            self.raw_ptbxl_data[idx]["ecg_data"]
        )
        ecg_path = self.raw_ptbxl_data[idx]["ecg_path"]
        reasoning_key = self._resolve_reasoning_key(self.raw_ptbxl_data[idx]["sample_id"])
        all_reasoning_data = self.reasoning_data[reasoning_key]

        llm_reasoning = all_reasoning_data["llm_reasoning"]
        llm_answer = all_reasoning_data["llm_answer"]
        gt_answer = all_reasoning_data["gt_answer"]
        answer_options = all_reasoning_data["answer_options"]

        if llm_answer is not None:
            ecg_reasonningtrace_censored = self.censor_diagnosis(
                llm_reasoning, target_phrase=llm_answer
            )
        else:
            ecg_reasonningtrace_censored = llm_reasoning

        features_path = f"{ecg_path}_features_dict.pkl"
        with open(features_path, "rb") as f:
            ecg_features_dict = pickle.load(f)

        return_dict = {
            "ecg_reasoningtrace": llm_reasoning,
            "ecg_signal": ecg_data,
            "ecg_reasoningtrace_censored": ecg_reasonningtrace_censored,
            "waveform_path": ecg_path,
            "target": gt_answer,
            "prediction": llm_answer,
            "ecg_features_dict": ecg_features_dict,
            "answer_options": answer_options,
        }

        return return_dict