import argparse
import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd
import wfdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from ecg_reasoneval.utils.Base_API import ClaudeText_APIConfig, GeminiText_APIConfig
from ecg_reasoneval.paths_config import ECGQA_PARAPHRASED_TEST


def read_ecg_file(ecg_path):
    read_record = wfdb.rdrecord(ecg_path)
    signals = read_record.p_signal
    signal_names = read_record.sig_name
    return signals, signal_names


def get_ecg_prompt(signals, signal_names):
    PROMPT_ECG = "12 Lead 100hz ECG Signal as a 12x1000 array of numbers \n"
    for ch in range(len(signal_names)):
        ch_name = signal_names[ch]
        signal_ch = signals[::5, ch]
        PROMPT_ECG += f"Lead {ch_name}: {signal_ch}\n"
    return PROMPT_ECG


PROMPT_HEADER = """You are an expert cardiologist analyzing an 12-lead ECG (electrocardiogram) trace.

**TASK** 
Your task is to examine the given 12-lead ECG signal and provide a diagnosis. Please analyze the ECG and provide one of the diagnoses from the categories below. Then for each diagnosis, please explain your reasoning.

**GUIDELINES**
- Provide exactly one diagnosis for the ECG signal.
- The diagnosis should belong to one of the given categories under the **DIAGNOSIS CATEGORIES** section.
- For each diagnosis, please explain your reasoning.
- The diagnosis should be based on the ECG signal and do not hallucinate.
- Strictly follow the Output Format. Do not provide any other text or comments outside the Output Format. 

**OUTPUT FORMAT**
```json
{
    "prediction": "diagnosis_1",
    "reasoning": "reasoning_1"
}
```
"""


SUBSET_CATEGORIES = {
    "form": [
        "abnormal qrs",
        "atrial premature complex",
        "digitalis effect",
        "high qrs voltage",
        "inverted t-waves",
        "long qt-interval",
        "low amplitude t-wave",
        "low qrs voltages in the frontal and horizontal leads",
        "non-diagnostic t abnormalities",
        "non-specific st changes",
        "non-specific st depression",
        "non-specific st elevation",
        "non-specific t-wave changes",
        "none",
        "prolonged pr interval",
        "q waves present",
        "t-wave abnormality",
        "ventricular premature complex",
        "voltage criteria (qrs) for left ventricular hypertrophy",
    ],
    "rhythm": [
        "atrial fibrillation",
        "atrial flutter",
        "bigeminal pattern (unknown origin, supraventricular, or ventricular)",
        "none",
        "normal functioning artificial pacemaker",
        "sinus arrhythmia",
        "sinus bradycardia",
        "sinus rhythm",
        "sinus tachycardia",
        "supraventricular tachycardia",
    ],
    "diag": [
        "complete left bundle branch block",
        "complete right bundle branch block",
        "digitalis effect",
        "first degree av block",
        "incomplete left bundle branch block",
        "incomplete right bundle branch block",
        "ischemic in anterior leads",
        "ischemic in anterolateral leads",
        "ischemic in anteroseptal leads",
        "ischemic in inferior leads",
        "ischemic in inferolateral leads",
        "ischemic in lateral leads",
        "left anterior fascicular block",
        "left atrial overload/enlargement",
        "left posterior fascicular block",
        "left ventricular hypertrophy",
        "long qt-interval",
        "myocardial infarction in anterior leads",
        "myocardial infarction in anterolateral leads",
        "myocardial infarction in anteroseptal leads",
        "myocardial infarction in inferior leads",
        "myocardial infarction in inferolateral leads",
        "myocardial infarction in inferoposterior leads",
        "myocardial infarction in inferoposterolateral leads",
        "myocardial infarction in lateral leads",
        "myocardial infarction in posterior leads",
        "non-diagnostic t abnormalities",
        "non-specific intraventricular conduction disturbance (block)",
        "non-specific ischemic",
        "non-specific st changes",
        "none",
        "right atrial overload/enlargement",
        "subendocardial injury in anterolateral leads",
        "subendocardial injury in anteroseptal leads",
        "subendocardial injury in inferior leads",
        "subendocardial injury in inferolateral leads",
        "subendocardial injury in lateral leads",
    ],
}


def build_prompt(subset):
    categories = SUBSET_CATEGORIES[subset]
    categories_block = "\n".join([f" - {label}" for label in categories])
    return f"{PROMPT_HEADER}\n**DIAGNOSIS CATEGORIES**\n{categories_block}\n"


def get_ecg_plot(signals, signal_names, save_dir, ecg_filename, fs=500):
    image_path = os.path.join(save_dir, f"{ecg_filename}.png")
    # if os.path.exists(image_path):
    #     return image_path

    signals_t = signals.T
    n_channels = len(signal_names)

    fig, axes = plt.subplots(
        n_channels,
        1,
        figsize=(15, 1 * n_channels),
        sharex=True,
        gridspec_kw={'hspace': 0.1},
    )   

    fig.suptitle("12-lead ECG Signal", y=0.9)

    for i, (ax, lead) in enumerate(zip(axes, signal_names)):
        sig = signals_t[i]

        x_max = len(sig)
        y_min, y_max = sig.min() - 0.5, sig.max() + 0.5

        minor_step_x = int(0.04 * fs)
        ax.set_xticks(np.arange(0, x_max + 1, minor_step_x), minor=True)
        ax.set_yticks(np.arange(np.floor(y_min), np.ceil(y_max), 0.1), minor=True)

        major_step_x = int(0.2 * fs)
        major_ticks_x = np.arange(0, x_max + 1, major_step_x)

        major_ticks_y = np.arange(np.floor(y_min), np.ceil(y_max), 0.5)

        ax.set_xticks(major_ticks_x)
        ax.set_yticks(major_ticks_y)

        x_labels = [f"{int(t/fs)}s" if t % fs == 0 else "" for t in major_ticks_x]
        ax.set_xticklabels(x_labels)

        voltage_range = y_max - y_min

        y_labels = []
        for v in major_ticks_y:
            v = round(v, 1)

            if voltage_range > 3.0:
                if v % 1.0 == 0:
                    y_labels.append(f"{v}")
                else:
                    y_labels.append("")
            else:
                if v % 0.5 == 0:
                    y_labels.append(f"{v}")
                else:
                    y_labels.append("")

        ax.set_yticklabels(y_labels, fontsize=8)

        ax.grid(which='minor', color='#ffcccc', linestyle=':', linewidth=0.5)
        ax.grid(which='major', color='#ff9999', linestyle='-', linewidth=0.8)
        ax.set_axisbelow(True)

        ax.plot(sig, 'k', lw=1.2, alpha=0.9, zorder=10)

        ax.set_xlim(0, x_max)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylabel(lead, rotation=0, va='center', labelpad=25, fontweight='bold')

    fig.savefig(image_path, bbox_inches='tight', dpi=150)
    plt.close(fig)

    return image_path


def get_diagnosis_signals_as_plot(ecg_path, gemini_llm, subset):
    save_temp_path = os.path.dirname(ecg_path)
    ecg_save_name = os.path.basename(ecg_path)
    signals, signal_names = read_ecg_file(ecg_path)
    image_path = get_ecg_plot(signals, signal_names, save_temp_path, ecg_save_name)
    gemini_llm.init_client()
    _, response_json, response_text, _ = gemini_llm.send_chatmsg_with_image(
        build_prompt(subset), image_path
    )

    return response_json, response_text


def load_data(data_glob, subset):
    data = []
    for fname in sorted(glob.glob(data_glob)):
        with open(fname, "r") as file:
            data.extend(json.load(file))

    df = pd.DataFrame(data)
    if "sample_id" in df.columns and df["sample_id"].is_unique:
        df.set_index("sample_id", inplace=True)

    subset_to_id = {"form": 11, "rhythm": 10, "diag": 8}
    if subset and "template_id" in df.columns:
        template_id = subset_to_id[subset]
        df = df[df["template_id"] == template_id]
    df.to_csv(f"ecgqa_test_{subset}.csv")

    return df.reset_index()


def get_ecg_path(row, ecg_root):
    if "ecg_path" in row:
        path_value = row["ecg_path"]
    elif "waveform_path" in row:
        path_value = row["waveform_path"]
    else:
        raise KeyError("Missing ecg_path or waveform_path in data row.")

    if isinstance(path_value, (list, tuple)):
        path_value = path_value[0]

    if os.path.isabs(path_value):
        return path_value

    if ecg_root:
        return os.path.join(ecg_root, path_value)

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    return os.path.abspath(os.path.join(repo_root, path_value))


def get_target(row):
    if "diagnosis" in row:
        return row["diagnosis"]
    if "answer" in row:
        return row["answer"]
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-path", default="./baseline_data/geminitext_baseline")
    parser.add_argument("--llm-type", choices=["claude", "gemini"], default="claude")
    parser.add_argument("--llm-model", default="claude-opus-4-5-20251101")
    parser.add_argument("--max-tokens", type=int, default=10_000)
    parser.add_argument(
        "--data-glob",
        default=str(ECGQA_PARAPHRASED_TEST / "*.json"),
    )
    parser.add_argument("--subset", choices=["form", "rhythm", "diag"], default="rhythm")
    parser.add_argument("--ecg-root", default="")
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    os.makedirs(args.save_path, exist_ok=True)
    print(f"focusing on subset {args.subset}")
    df = load_data(args.data_glob, args.subset)

    def make_llm():
        if args.llm_type == "gemini":
            return GeminiText_APIConfig(model_name=args.llm_model)
        return ClaudeText_APIConfig(model_name=args.llm_model, max_tokens=args.max_tokens)

    cleaned_ecg_paths = []
    all_responses = []
    failures = []

    if args.parallel:
        def process_index(i):
            row = df.iloc[i]
            ecg_path = get_ecg_path(row, args.ecg_root)
            max_retries = 60
            retry_delay = 60
            last_error = None
            for attempt in range(max_retries + 1):
                try:
                    llm = make_llm()
                    response_json, response_text = get_diagnosis_signals_as_plot(
                        ecg_path, llm, args.subset
                    )
                    if response_json is None:
                        response_json = {"raw_response": response_text}
                    response_json["target"] = get_target(row)
                    response_json["waveform_path"] = ecg_path
                    return {"response": response_json, "failure": None}
                except Exception as e:
                    last_error = str(e)
                    if attempt < max_retries:
                        delay_minutes = retry_delay // 60
                        print(
                            f"Failed to get response for {ecg_path}: {e}. "
                            f"Resetting and retrying in {delay_minutes} minutes "
                            f"(attempt {attempt + 1}/{max_retries})..."
                        )
                        time.sleep(retry_delay)
                        continue
                    print(f"Failed to get response for {ecg_path}: {e}")
                    return {
                        "response": None,
                        "failure": {"waveform_path": ecg_path, "error": last_error},
                    }

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(process_index, i): i for i in range(df.shape[0])}
            for future in tqdm(as_completed(futures), total=df.shape[0]):
                result = future.result()
                if result["response"] is not None:
                    all_responses.append(result["response"])
                if result["failure"] is not None:
                    failures.append(result["failure"])
    else:
        llm = make_llm()
        for i in tqdm(range(df.shape[0])):
            row = df.iloc[i]
            ecg_path = get_ecg_path(row, args.ecg_root)
            try:
                response_json, response_text = get_diagnosis_signals_as_plot(
                    ecg_path, llm, args.subset
                )
                if response_json is None:
                    response_json = {"raw_response": response_text}
                response_json["target"] = get_target(row)
                response_json["waveform_path"] = ecg_path
                all_responses.append(response_json)
            except Exception as e:
                print(f"Failed to get response for {ecg_path}: {e}")
                failures.append({"waveform_path": ecg_path, "error": str(e)})
                continue

    filename = (
        f"{datetime.now().strftime('%y-%m-%d-%H-%M')}_ecgqa_{args.subset}_"
        f"{args.llm_model}PLOT_responses.json"
    )
    output_path = os.path.join(args.save_path, filename)
    with open(output_path, "w") as file:
        json.dump(all_responses, file, indent=2)

    failures_filename = (
        f"{datetime.now().strftime('%y-%m-%d-%H-%M')}_ecgqa_{args.subset}_"
        f"{args.llm_model}PLOT_failures.json"
    )
    failures_path = os.path.join(args.save_path, failures_filename)
    with open(failures_path, "w") as file:
        json.dump(failures, file, indent=2)
