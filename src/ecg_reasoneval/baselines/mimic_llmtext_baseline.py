import os
import re
import json
import wfdb
import pandas as pd
from ecg_reasoneval.utils.Base_API import GeminiText_APIConfig, ClaudeText_APIConfig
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

def get_diagnosis_signals_as_array(ecg_path, gemini_llm):
    signals, signal_names = read_ecg_file(ecg_path)
    PROMPT_ECG = get_ecg_prompt(signals, signal_names)
    FULL_PROMPT = PROMPT_ECG + '\n' + PROMPT_1
    gemini_llm.init_client()
    _, response_json, response_text, _ = gemini_llm.send_chatmsg(FULL_PROMPT)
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
    parser.add_argument("--workers", type=int, default=8)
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
            try:
                llm = make_llm()
                response_json, response_text = get_diagnosis_signals_as_array(ecg_path, llm)
                if response_json is None:
                    response_json = {"raw_response": response_text}
                response_json["target"] = df.iloc[i]["diagnosis"]
                response_json["waveform_path"] = ecg_path
                return {"response": response_json, "failure": None}
            except Exception as e:
                print(f"Failed to get response for {ecg_path}: {e}")
                return {"response": None, "failure": {"waveform_path": ecg_path, "error": str(e)}}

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
                response_json, response_text = get_diagnosis_signals_as_array(ecg_path, llm)
                if response_json is None:
                    response_json = {"raw_response": response_text}
                response_json["target"] = df.iloc[i]["diagnosis"]
                response_json["waveform_path"] = ecg_path
                all_responses.append(response_json)
            except Exception as e:
                print(f"Failed to get response for {ecg_path}: {e}")
                failures.append({"waveform_path": ecg_path, "error": str(e)})
                continue

    filename = f"{datetime.now().strftime('%y-%m-%d-%H-%M')}_{args.llm_model}_responses.json"
    output_path = os.path.join(args.save_path, filename)
    with open(output_path, "w") as file:
        json.dump(all_responses, file, indent=2)

    failures_filename = f"{datetime.now().strftime('%y-%m-%d-%H-%M')}_{args.llm_model}_failures.json"
    failures_path = os.path.join(args.save_path, failures_filename)
    with open(failures_path, "w") as file:
        json.dump(failures, file, indent=2)