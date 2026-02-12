import os
import time
import re
import json
import wfdb
import pandas as pd
from ecg_reasoneval.utils.Base_API import GeminiText_APIConfig, ClaudeText_APIConfig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import argparse
import numpy as np
from tqdm import tqdm
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed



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


PROMPT_1 = """You are an expert cardiologist analyzing an 12-lead ECG (electrocardiogram) trace.

**TASK** 
Your task is to examine the given 12-lead ECG signal and provide a diagnosis. Please analyze the ECG and provide one of the diagnoses from the categories below. Then for each diagnosis, please explain your reasoning.

**DIAGNOSIS CATEGORIES**
 - left bundle branch block
 - supraventricular tachycardia
 - right bundle branch block
 - ventricular premature depolarization (pvcs)
 - long qt syndrome
 - st segment elevation (stemi) myocardial infarction
 - atrial flutter
 - atrial fibrillation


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
def get_ecg_plot(signals, signal_names, save_dir, ecg_filename, fs=500):
    """
    Generates an ECG plot with x-axis labels every second, ensuring 10s is included.
    fs: Sampling rate (default 500Hz)
    """
    image_path = os.path.join(save_dir, f"{ecg_filename}.png")
    # if os.path.exists(image_path):
    #     return image_path

    signals_t = signals.T
    n_channels = len(signal_names)
    
    fig, axes = plt.subplots(n_channels, 1, figsize=(15, 1 * n_channels), sharex=True, gridspec_kw={'hspace': 0.1})
    
    fig.suptitle(f"12-lead ECG Signal", y=0.9)

    for i, (ax, lead) in enumerate(zip(axes, signal_names)):
        sig = signals_t[i]
        
        x_max = len(sig)
        y_min, y_max = sig.min() - 0.5, sig.max() + 0.5
        
        # 1. Grid Logic (Standard Medical Grid)
        # Minor: 0.04s / 0.1mV
        minor_step_x = int(0.04 * fs)
        ax.set_xticks(np.arange(0, x_max + 1, minor_step_x), minor=True)
        ax.set_yticks(np.arange(np.floor(y_min), np.ceil(y_max), 0.1), minor=True)
        
        # Major: 0.2s / 0.5mV
        major_step_x = int(0.2 * fs)
        major_ticks_x = np.arange(0, x_max + 1, major_step_x)
        
        # Determine Major Y Ticks (Grid Lines)
        # We always want grid lines at 0.5 intervals
        major_ticks_y = np.arange(np.floor(y_min), np.ceil(y_max), 0.5)
        
        ax.set_xticks(major_ticks_x)
        ax.set_yticks(major_ticks_y)
        
        # 2. X-Axis Labels (Time)
        # Only label full seconds
        x_labels = [f"{int(t/fs)}s" if t % fs == 0 else "" for t in major_ticks_x]
        ax.set_xticklabels(x_labels)

        # 3. Y-Axis Labels (Voltage) - DECLUTTERING LOGIC
        # If the range is huge (> 3.0mV), only label integer values (0, 1, 2...)
        # Otherwise, label every 0.5mV (0, 0.5, 1.0...)
        voltage_range = y_max - y_min
        
        y_labels = []
        for v in major_ticks_y:
            # Avoid floating point errors (e.g., 0.300000004)
            v = round(v, 1)
            
            if voltage_range > 3.0:
                # Dense signal: Label only integers (e.g., -1.0, 0.0, 1.0)
                if v % 1.0 == 0:
                    y_labels.append(f"{v}")
                else:
                    y_labels.append("")
            else:
                # Normal signal: Label every 0.5mV (standard)
                if v % 0.5 == 0:
                    y_labels.append(f"{v}")
                else:
                    y_labels.append("")

        ax.set_yticklabels(y_labels, fontsize=8)

        # Style the Grid
        ax.grid(which='minor', color='#ffcccc', linestyle=':', linewidth=0.5)
        ax.grid(which='major', color='#ff9999', linestyle='-', linewidth=0.8)
        ax.set_axisbelow(True)

        # Plot Signal
        ax.plot(sig, 'k', lw=1.2, alpha=0.9, zorder=10)
        
        # Force x-limit
        ax.set_xlim(0, x_max)

        # Styling
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylabel(lead, rotation=0, va='center', labelpad=25, fontweight='bold')

    fig.savefig(image_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    
    return image_path

def get_diagnosis_signals_as_plot(ecg_path, gemini_llm):
    save_temp_path = os.path.dirname(ecg_path)
    ecg_save_name = os.path.basename(ecg_path)
    signals, signal_names = read_ecg_file(ecg_path)
    image_path = get_ecg_plot(signals, signal_names, save_temp_path, ecg_save_name)
    gemini_llm.init_client()
    _,response_json,response_text,_ = gemini_llm.send_chatmsg_with_image(PROMPT_1, image_path)
  
    return response_json, response_text



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-path", default="./baseline_data/geminitext_baseline")
    parser.add_argument("--llm-type", choices=["claude", "gemini"], default="claude")
    parser.add_argument("--llm-model", default="claude-opus-4-5-20251101")
    parser.add_argument("--max-tokens", type=int, default=10_000)
    parser.add_argument("--ecg-path-file", default="../../../data/processed/mimic-iv-note-ecg_processed_filtered_test.csv")
    parser.add_argument("--ecg-root", default="../../../data/raw/mimic-iv-ecg")
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    os.makedirs(args.save_path, exist_ok=True)
    df = pd.read_csv(args.ecg_path_file)

    def make_llm():
        if args.llm_type == "gemini":
            return GeminiText_APIConfig(model_name=args.llm_model)
        return ClaudeText_APIConfig(model_name=args.llm_model, max_tokens=args.max_tokens)

    cleaned_ecg_paths = []
    all_responses = []
    failures = []

    if args.parallel:
        def process_index(i):
            ecg_path = os.path.join(args.ecg_root, df.iloc[i]["waveform_path"])
            max_retries = 60
            retry_delay = 60
            last_error = None
            for attempt in range(max_retries + 1):
                try:
                    llm = make_llm()
                    response_json, response_text = get_diagnosis_signals_as_plot(
                        ecg_path, llm
                    )
                    if response_json is None:
                        response_json = {"raw_response": response_text}
                    response_json["target"] = df.iloc[i]["diagnosis"]
                    response_json["waveform_path"] = ecg_path
                    return {"response": response_json, "failure": None}
                except Exception as e:
                    last_error = str(e)
                    # if attempt < max_retries:
                    #     delay_minutes = retry_delay // 60
                    #     print(
                    #         f"Failed to get response for {ecg_path}: {e}. "
                    #         f"Resetting and retrying in {delay_minutes} minutes "
                    #         f"(attempt {attempt + 1}/{max_retries})..."
                    #     )
                    #     time.sleep(retry_delay)
                    #     continue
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
            ecg_path = os.path.join(args.ecg_root, df.iloc[i]["waveform_path"])
            try:
                response_json, response_text = get_diagnosis_signals_as_plot(ecg_path, llm)
                if response_json is None:
                    response_json = {"raw_response": response_text}
                response_json["target"] = df.iloc[i]["diagnosis"]
                response_json["waveform_path"] = ecg_path
                all_responses.append(response_json)
            except Exception as e:
                print(f"Failed to get response for {ecg_path}: {e}")
                failures.append({"waveform_path": ecg_path, "error": str(e)})
                continue
            import pdb; pdb.set_trace()

    filename = f"{datetime.now().strftime('%y-%m-%d-%H-%M')}_{args.llm_model}_responses.json"
    output_path = os.path.join(args.save_path, filename)
    with open(output_path, "w") as file:
        json.dump(all_responses, file, indent=2)

    failures_filename = f"{datetime.now().strftime('%y-%m-%d-%H-%M')}_{args.llm_model}_failures.json"
    failures_path = os.path.join(args.save_path, failures_filename)
    with open(failures_path, "w") as file:
        json.dump(failures, file, indent=2)