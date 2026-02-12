"""
Data Science Agent Code.
"""
import json
import time
from ecg_reasoneval.utils.utils import PrintLog
import traceback
import copy
import numpy as np
import pandas as pd

class PerceptionAgent():
    def __init__(self,
                 llmtext_apiconfig,
                 ecg_channels,
                 max_fails: int = 5,
                 verbose=10,
                 print_logger: PrintLog = PrintLog(),
                 use_two_agents: bool = False,
                 use_initial_singlestep: bool = False,
                 use_initial_notools: bool = False,
                 llmtext_apiconfig_findings=None,
                 llmtext_apiconfig_code=None,
                 ):
        self.llmtext_apiconfig = llmtext_apiconfig
        self.llmtext_apiconfig.init_client()

        self.llmtext_apiconfig_findings = llmtext_apiconfig_findings or llmtext_apiconfig
        self.llmtext_apiconfig_code = llmtext_apiconfig_code or llmtext_apiconfig
        if self.llmtext_apiconfig_findings is not self.llmtext_apiconfig:
            self.llmtext_apiconfig_findings.init_client()
        if self.llmtext_apiconfig_code is not self.llmtext_apiconfig and self.llmtext_apiconfig_code is not self.llmtext_apiconfig_findings:
            self.llmtext_apiconfig_code.init_client()

        self.ecg_channels = ecg_channels

        self.max_fails = max_fails
        self.verbose = verbose
        self.pl = copy.copy(print_logger)
        self.pl.print = verbose > 0
        self.use_two_agents = use_two_agents
        self.use_initial_singlestep = use_initial_singlestep
        self.use_initial_notools = use_initial_notools

    def send_chatmsg(self, text):
        start_time = time.time()

        function_code, json_list, response_text, response = self.llmtext_apiconfig.send_chatmsg(text)

        self.pl.printlog(f"API Call Duration: {time.time() - start_time:.2f} seconds")
        self.pl.printlog(f"Full Response:\n{response_text}", print=self.verbose >= 10)
        return function_code, json_list, response_text, response

    def send_chatmsg_findings(self, text):
        start_time = time.time()
        function_code, json_list, response_text, response = self.llmtext_apiconfig_findings.send_chatmsg(text)
        self.pl.printlog(f"Findings API Call Duration: {time.time() - start_time:.2f} seconds")
        self.pl.printlog(f"Findings Full Response:\n{response_text}", print=self.verbose >= 10)
        return function_code, json_list, response_text, response

    def send_chatmsg_code(self, text):
        start_time = time.time()
        function_code, json_list, response_text, response = self.llmtext_apiconfig_code.send_chatmsg(text)
        self.pl.printlog(f"Code API Call Duration: {time.time() - start_time:.2f} seconds")
        self.pl.printlog(f"Code Full Response:\n{response_text}", print=self.verbose >= 10)
        return function_code, json_list, response_text, response

    def run__verify_perception(self, function_code, ecg_signal, ecg_features_dict):
        self.pl.printlog(f"------------ Running Python Function ------------")

        try:
            namespace = {} 
            exec(function_code, namespace, namespace)
            if self.use_initial_notools:
                findings_checks = namespace['verify_perception'](ecg_signal)
            else:
                findings_checks = namespace['verify_perception'](ecg_signal, ecg_features_dict)
            if isinstance(findings_checks, dict):
                result = all(findings_checks.values())
            else:
                result = findings_checks
                findings_checks = None
            self.pl.printlog(f"verify_perception worked!")
            self.pl.printlog(f"Result is {result}")

            return result, findings_checks

        except Exception as e:
            error_trace = traceback.format_exc()
            self.pl.printlog(f"-----------------------------------------------")
            self.pl.printlog(f"----------- verify_perception failed -----------")
            self.pl.printlog(f"-----------------------------------------------")
            self.pl.printlog(f"{error_trace}")

            return error_trace, None

    def perception_initial(self, reasoning_trace: str, 
                           ecg_signal: np.array, ecg_features_dict: pd.DataFrame):
        self.pl.printlog(f"------------ Calling {self.llmtext_apiconfig.model_name} to generate code for (1) Perception ------------")

        if self.use_two_agents:
            findings_prompt = perception_prompt_findings(reasoning_trace)
            _, findings_json, findings_response_text, findings_response = self.send_chatmsg_findings(findings_prompt)

            code_prompt = perception_prompt_code(
                reasoning_trace,
                self.ecg_channels,
                findings_json
            )
            function_code, _, response_text, response = self.send_chatmsg_code(code_prompt)
            result, findings_checks = self.run__verify_perception(function_code, ecg_signal, ecg_features_dict)

            return result, {
                "findings_checks": findings_checks,
                "function_code": function_code,
                "findings_quotes": findings_json,
                "response_text": response_text,
                "response": response,
                "findings_response_text": findings_response_text,
                "findings_response": findings_response,
            }
        else:
            if self.use_initial_notools:
                prompt = perception_prompt_initial_notools(reasoning_trace, self.ecg_channels)
            elif self.use_initial_singlestep:
                prompt = perception_prompt_initial_singlestep(reasoning_trace, self.ecg_channels)
            else:
                prompt = perception_prompt_initial(reasoning_trace, self.ecg_channels)
            function_code, json_list, response_text, response = self.send_chatmsg(prompt)
            result, findings_checks = self.run__verify_perception(function_code, ecg_signal, ecg_features_dict)

            return result, {"findings_checks": findings_checks,"function_code": function_code, "findings_quotes": json_list, "response_text": response_text, "response": response}
    
    def perception_debug(self, error_trace: str,
                         ecg_signal: np.array, ecg_features_dict: pd.DataFrame,
                         fix_iter: int = 0):
        self.pl.printlog(f"------------ Sending Fix #{fix_iter} Request  ------------")

        prompt = perception_prompt_debug(error_trace)
        function_code, json_list, response_text, response = self.send_chatmsg(prompt)
        llm_dict = {"function_code": function_code, "findings_quotes": json_list, "response_text": response_text, "response": response}

        if "Perception is too abstract" == response_text[:26]:
            return response_text, llm_dict
        else:
            result, findings_checks = self.run__verify_perception(function_code, ecg_signal, ecg_features_dict)
            llm_dict["findings_checks"] = findings_checks
            return result, llm_dict
    
    def perception_mainloop(self, reasoning_trace: str, 
                            ecg_signal: np.array, ecg_features_dict: pd.DataFrame):
        response_history = []
        result, llm_dict = self.perception_initial(reasoning_trace, ecg_signal, ecg_features_dict)
        response_history.append(llm_dict)

        fix_iter = 0
        while isinstance(result, str):
            if "Perception is too abstract" == result[:26] or fix_iter >= self.max_fails:
                self.pl.printlog(f"----------- Perception is too abstract, killing after {fix_iter} fix attempts-----------")
                result = f"TooAbstract_{fix_iter}: {result}"
                break
            fix_iter += 1
            result, llm_dict = self.perception_debug(result, ecg_signal, ecg_features_dict, fix_iter)
            response_history.append(llm_dict)
            
        return result, fix_iter, response_history
        

        
def perception_prompt_findings(reasoning_trace: str):
    prompt = f"""
        **System Prompt:**\
        You are an ECG analysis expert, Cardiac Electrophysiologist, and a data scientist.

        **Target Reasoning Trace:**\
        {reasoning_trace}

        **Your Task:**
        1.  **Extract Findings (JSON Format):**
            -   Parse the reasoning trace and extract every specific, verifiable ECG finding. If anything is non-specific, such as "Artifact is present", then ignore the finding. Ignore any "diagnostic" conditions, such as "Right bundle-branch block". Focus on rhythm or form properties of the ECG signal. Also, ignore any findings that have to do with a pacemaker, such as "paced rhythm".
            -   Output this as a **JSON Dictionary** inside a ```json``` code block.
            -   Each dictionary must have:
                -   `key` (str): The short name of the finding (e.g., "ST Elevation V1").
                -   `value` (List[str]): A list of specific, exact quotes from the trace corresponding to the finding. These must be exact quotes from the **Target Reasoning Trace**. Do not make assumptions
        -   Do NOT output any Python in your response.

        **Output JSON Format Example:**
        ```json
            {{"Sinus Tachycardia": ["Heart rate is mentioned as >100 bpm"],
              "ST Elevation in V1": ["there is an ST Elevation in V1 of approximately 0.2 mV, which is consistent with early repolarization or acute ischemia in the septal region."]}}
        ```
        """
    return prompt


def perception_prompt_code(reasoning_trace: str, ecg_leads_available, findings_json):
    findings_json_text = json.dumps(findings_json, ensure_ascii=True, indent=2)
    prompt = f"""
        **System Prompt:**\
        You are an ECG analysis expert, Cardiac Electrophysiologist, and a data scientist.

        **Input Data:**
        -   `ecg_signal` (numpy.array) shape (12, 5000): 12-lead 10s ECG, fs=500Hz in this lead order `{ecg_leads_available}`.
        -   `ecg_features_dict` (Dict[str, Dict]): Pre-computed features extracted from an ECG segmentation algorithm.
            -   The dictionary is keyed by lead name (e.g., 'I', 'V1'). Each value is a dictionary of features for that lead.

       -   **Data Schema and Structure:**
            -   The inner dictionaries contain "Scalar Values" (floats) and "Array Values" (1D NumPy arrays).
            -   **Top-Level Keys Available (Leads):**
                -   `{ecg_leads_available}`
            -   **Inner Dictionary Keys (Features):**
                -   **Scalar Values (float):** -   `'avg_PR_interval_(msec)', 'avg_QRS_interval_(msec)', 'avg_QT_interval_(msec)', 'avg_QTc_interval_(msec)', 'avg_RR_interval_(msec)', 'avg_heart_rate_(bpm)', 'avg_ST_segment_(msec)', 'avg_P_peak_amp_(mv)', 'avg_QRS_peak_amp_(mv)', 'avg_T_peak_amp_(mv)', 'avg_ST_deviation_(mv)'`
                -   **Array Values (np.ndarray[float]):** -   `'RR_intervals_(msec)'`
                -   **Array Values (np.ndarray[int]):** -   `'P_on_idxs', 'P_off_idxs', 'QRS_on_idxs', 'QRS_off_idxs', 'T_on_idxs', 'T_off_idxs'`

        **Target Reasoning Trace:**\
        {reasoning_trace}

        **Extracted Findings (from a separate agent):**
        ```json
        {findings_json_text}
        ```

        **Your Task:**
        -   Write a Python function `verify_perception(ecg_signal, ecg_features_dict)` inside a ```python``` code block.
        -   Use the extracted findings and quotes above as the *only* claims to verify.
        -   Return a dictionary `findings_checks` where each key is the specific claim string from the JSON dictionary keys (strings), and values are the boolean result of the check.
        -   The check should be based on the specific quotes, not on just the "finding" label.
        -   Do NOT output any JSON in your response.
        """
    return prompt


def perception_prompt_initial(reasoning_trace: str, ecg_leads_available):
    prompt = f"""
        **System Prompt:**\
        You are an ECG analysis expert, Cardiac Electrophysiologist, and a data scientist.

        **Input Data:**
        -   `ecg_signal` (numpy.array) shape (12, 5000): 12-lead 10s ECG, fs=500Hz in this lead order `{ecg_leads_available}`.
        -   `ecg_features_dict` (Dict[str, Dict]): Pre-computed features extracted from an ECG segmentation algorithm.
            -   The dictionary is keyed by lead name (e.g., 'I', 'V1'). Each value is a dictionary of features for that lead.

       -   **Data Schema and Structure:**
            -   The inner dictionaries contain "Scalar Values" (floats) and "Array Values" (1D NumPy arrays).
            -   **Top-Level Keys Available (Leads):**
                -   `{ecg_leads_available}`
            -   **Inner Dictionary Keys (Features):**
                -   **Scalar Values (float):** -   `'avg_PR_interval_(msec)', 'avg_QRS_interval_(msec)', 'avg_QT_interval_(msec)', 'avg_QTc_interval_(msec)', 'avg_RR_interval_(msec)', 'avg_heart_rate_(bpm)', 'avg_ST_segment_(msec)', 'avg_P_peak_amp_(mv)', 'avg_QRS_peak_amp_(mv)', 'avg_T_peak_amp_(mv)', 'avg_ST_deviation_(mv)'`
                -   **Array Values (np.ndarray[float]):** -   `'RR_intervals_(msec)'`
                -   **Array Values (np.ndarray[int]):** -   `'P_on_idxs', 'P_off_idxs', 'QRS_on_idxs', 'QRS_off_idxs', 'T_on_idxs', 'T_off_idxs'`

        -   **Example `ecg_features_dict` Construction:**
            Below is a runnable code snippet that creates a sample dictionary. It uses a **subset of the features listed above** but demonstrates the **exact data structure** you will receive.
            ```python
            import numpy as np

            # Nested dictionary structure: Lead Name -> Feature Name -> Value
            ecg_features_dict = {{
                'I': {{
                    'avg_QRS_interval_(msec)': 71.0,  # Scalar float
                    'P_on_idxs': np.array([198, 890, 1488, 2500]) # 1D NumPy array
                }},
                'II': {{
                    'avg_QRS_interval_(msec)': 87.25,
                    'P_on_idxs': np.array([197, 889, 1488, 2502])
                }},
                'aVF': {{
                    'avg_QRS_interval_(msec)': 88.25,
                    'P_on_idxs': np.array([197, 889, 1488, 2505])
                }}
            }}
            # Access example: ecg_features_dict['V1']['avg_heart_rate_(bpm)']
            ```

        **Target Reasoning Trace:**\
        {reasoning_trace}

        **Your Task:**
        1.  **Extract Findings (JSON Format):**
            -   Parse the reasoning trace and extract every specific, verifiable ECG finding. If anything is non-specific, such as "Artifact is present", then ignore the finding. Ignore any "diagnostic" conditions, such as "Right bundle-branch block". Focus on rhythm or form properties of the ECG signal. Also, ignore any findings that have to do with a pacemaker, such as "paced rhythm".
            -   Output this as a **JSON Dictionary** inside a ```json``` code block.
            -   Each dictionary must have:
                -   `key` (str): The short name of the finding (e.g., "ST Elevation V1").
                -   `value` (List[str]): A list of specific, exact quotes from the trace corresponding to the finding. These must be exact quotes from the **Target Reasoning Trace**. Do not make assumptions

        2.  **Write Verification Function (Python Format):**
            -   Write a Python function `verify_perception(ecg_signal, ecg_features_dict)` inside a ```python``` code block.
            -   Return a dictionary `findings_checks` where each key are the specific claims from the keys of the JSON dictionary (strings) and values are the boolean result of the check. The check should be based on the specific quotes, not on just the "finding", key of the dictionary.

        **Output JSON Format Example:**
        ```json
            {{"Sinus Tachycardia": ["Heart rate is mentioned as >100 bpm"],
              "ST Elevation in V1": ["there is an ST Elevation in V1 of approximately 0.2 mV, which is consistent with early repolarization or acute ischemia in the septal region."]}}
        ```
        **Output Python Format Function Example:**
        ```python
        def verify_perception(ecg_signal, ecg_features_dict):
            import numpy as np

            findings_checks = {{}}

            # Check 1: "Sinus Tachycardia"
            hr = ecg_features_dict['II']['avg_heart_rate_(bpm)'].mean()
            findings_checks['Sinus Tachycardia'] = bool(hr > 100)

            # Check 2: "ST Elevation in V1"
            v1_dict = ecg_features_dict['V1'].iloc[0]
            # (Logic to check ST elevation...)
            findings_checks['ST Elevation in V1'] = bool(st_val > 0.1)

            return findings_checks
        ```
        """
    return prompt


def perception_prompt_initial_notools(reasoning_trace: str, ecg_leads_available):
    prompt = f"""
        **System Prompt:**\
        You are an ECG analysis expert, Cardiac Electrophysiologist, and a data scientist.

        **Input Data:**
        -   `ecg_signal` (numpy.array) shape (12, 5000): 12-lead 10s ECG, fs=500Hz in this lead order `{ecg_leads_available}`.

        **Target Reasoning Trace:**\
        {reasoning_trace}

        **Your Task:**
        1.  **Extract Findings (JSON Format):**
            -   Parse the reasoning trace and extract every specific, verifiable ECG finding. If anything is non-specific, such as "Artifact is present", then ignore the finding. Ignore any "diagnostic" conditions, such as "Right bundle-branch block". Focus on rhythm or form properties of the ECG signal. Also, ignore any findings that have to do with a pacemaker, such as "paced rhythm".
            -   Output this as a **JSON Dictionary** inside a ```json``` code block.
            -   Each dictionary must have:
                -   `key` (str): The short name of the finding (e.g., "ST Elevation V1").
                -   `value` (List[str]): A list of specific, exact quotes from the trace corresponding to the finding. These must be exact quotes from the **Target Reasoning Trace**. Do not make assumptions

        2.  **Write Verification Function (Python Format):**
            -   Write a Python function `verify_perception(ecg_signal)` inside a ```python``` code block.
            -   Return a dictionary `findings_checks` where each key are the specific claims from the keys of the JSON dictionary (strings) and values are the boolean result of the check. The check should be based on the specific quotes, not on just the "finding", key of the dictionary.

        **Output JSON Format Example:**
        ```json
            {{"Sinus Tachycardia": ["Heart rate is mentioned as >100 bpm"],
              "ST Elevation in V1": ["there is an ST Elevation in V1 of approximately 0.2 mV, which is consistent with early repolarization or acute ischemia in the septal region."]}}
        ```
        **Output Python Format Function Example:**
        ```python
        def verify_perception(ecg_signal):
            import numpy as np

            findings_checks = {{}}

            # Check 1: "Sinus Tachycardia"
            hr = calc_hr(ecg_signal)
            findings_checks['Sinus Tachycardia'] = bool(hr > 100)

            # Check 2: "ST Elevation in V1"
            st_val = calc_st_elevation(ecg_signal)
            # (Logic to check ST elevation...)
            findings_checks['ST Elevation in V1'] = bool(st_val > 0.1)

            return findings_checks
        ```
        """
    return prompt



# simple version without returning json
def perception_prompt_initial_singlestep(reasoning_trace: str, ecg_leads_available):
    prompt = f"""
        **System Prompt:**\
        You are an ECG analysis expert, Cardiac Electrophysiologist, and a data scientist.
        
        **Input Data:**
        -   `ecg_signal` (numpy.array) shape (12, 5000): 12-lead 10s ECG, fs=500Hz in this lead order `{ecg_leads_available}`.
        -   `ecg_features_dict` (Dict[str, Dict]): Pre-computed features extracted from an ECG segmentation algorithm.
            -   The dictionary is keyed by lead name (e.g., 'I', 'V1'). Each value is a dictionary of features for that lead.        
        
       -   **Data Schema and Structure:**
            -   The inner dictionaries contain "Scalar Values" (floats) and "Array Values" (1D NumPy arrays).
            -   **Top-Level Keys Available (Leads):**
                -   `{ecg_leads_available}`
            -   **Inner Dictionary Keys (Features):**
                -   **Scalar Values (float):** -   `'avg_PR_interval_(msec)', 'avg_QRS_interval_(msec)', 'avg_QT_interval_(msec)', 'avg_QTc_interval_(msec)', 'avg_RR_interval_(msec)', 'avg_heart_rate_(bpm)', 'avg_ST_segment_(msec)', 'avg_P_peak_amp_(mv)', 'avg_QRS_peak_amp_(mv)', 'avg_T_peak_amp_(mv)', 'avg_ST_deviation_(mv)'`
                -   **Array Values (np.ndarray[float]):** -   `'RR_intervals_(msec)'`
                -   **Array Values (np.ndarray[int]):** -   `'P_on_idxs', 'P_off_idxs', 'QRS_on_idxs', 'QRS_off_idxs', 'T_on_idxs', 'T_off_idxs'`

        -   **Example `ecg_features_dict` Construction:**
            Below is a runnable code snippet that creates a sample dictionary. It uses a **subset of the features listed above** but demonstrates the **exact data structure** you will receive.
            ```python
            import numpy as np

            # Nested dictionary structure: Lead Name -> Feature Name -> Value
            ecg_features_dict = {{
                'I': {{
                    'avg_QRS_interval_(msec)': 71.0,  # Scalar float
                    'P_on_idxs': np.array([198, 890, 1488, 2500]) # 1D NumPy array
                }},
                'II': {{
                    'avg_QRS_interval_(msec)': 87.25,
                    'P_on_idxs': np.array([197, 889, 1488, 2502])
                }},
                'aVF': {{
                    'avg_QRS_interval_(msec)': 88.25,
                    'P_on_idxs': np.array([197, 889, 1488, 2505])
                }}
            }}
            # Access example: ecg_features_dict['V1']['avg_heart_rate_(bpm)']
            ```

        **Target Reasoning Trace:**\
        {reasoning_trace}

        **Your Task:**

        1.  **Write Verification Function (Python Format):**
            -   Write a Python function `verify_perception(ecg_signal, ecg_features_dict)` inside a ```python``` code block.
            -   Return a bool `perception_result` where it is true if every finding in the reasoning trace is supported by the data.


        **Output Python Format Function Example:**
        ```python
        def verify_perception(ecg_signal, ecg_features_dict):
            import numpy as np
            

            # Check 1: "Sinus Tachycardia"
            hr = ecg_features_dict['II']['avg_heart_rate_(bpm)'].mean()
            sinus_tachycardia_perception = bool(hr > 100)

            # Check 2: "ST Elevation in V1"
            v1_dict = ecg_features_dict['V1'].iloc[0]
            # (Logic to check ST elevation...)
            st_elevation_in_v1_perception = bool(st_val > 0.1)

            return sinus_tachycardia_perception and st_elevation_in_v1_perception
        ```
        """
    return prompt


def perception_prompt_debug(error_trace):
    prompt = f"""
        **System Prompt:**
        The previous function execution failed. Please analyze the error trace and fix the `verify_perception` function.

        **Your Task:**
        1.  **Analyze** the error trace to determine why the code failed (e.g., shape mismatch, invalid key access, logic error).
        2.  **Re-write** the full Python function `verify_perception(ecg_signal, ecg_features_dict)` to fix the issue. Explain what the issue was as well.
        3.  **Abstractness Check:** If the reasoning trace is truly too abstract to verify with the given data (e.g., requires historical patient data not in the inputs), return ONLY the text "Perception is too abstract: {{REASONING}}" with REASONING filled out and do not generate code.

        **Considerations:**
        -   Do not infer or add checks for other criteria that might be part of a full diagnostic algorithm unless they are explicitly stated in the reasoning trace. The function must be a direct and literal translation of the text's claims into code.
        -   Do not put any try except blocks in the code. If the code is written incorrectly, then an error should be thrown to make it clear that the code must be fixed.
        -   Do not add a main function, only return the `verify_perception(ecg_signal, ecg_features_dict)` function or "Perception is too abstract: [REASONING]" with the reasoning filled out.

        **Error Trace:**
        {error_trace}
    """
    return prompt
