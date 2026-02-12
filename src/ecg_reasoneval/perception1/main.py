"""
Main runner for (1) Perception.
"""
import multiprocessing
import os
import time
from datetime import datetime
from tqdm import tqdm
from functools import partial
import pandas as pd
from ecg_reasoneval.perception1.feature_extraction import feature_extract, clean_full_signal
from ecg_reasoneval.perception1.agent import PerceptionAgent
from ecg_reasoneval.utils.utils import PrintLog
from ecg_reasoneval.utils.Base_API import LLMText_APIConfig
import pickle

class Perception_Config():
    def __init__(self, 
                 llmtext_apiconfig: LLMText_APIConfig,
                 num_workers=64,
                 verbose=None,
                 use_two_agents: bool = False,
                 use_initial_singlestep: bool = False,
                 use_initial_notools: bool = False,
                 rules_based_segment: bool = False,
                 llmtext_apiconfig_findings: LLMText_APIConfig = None,
                 llmtext_apiconfig_code: LLMText_APIConfig = None,
                 debug_i=None):
        self.llmtext_apiconfig = llmtext_apiconfig
        self.num_workers = num_workers
        self.verbose = verbose
        self.use_two_agents = use_two_agents
        self.use_initial_singlestep = use_initial_singlestep
        self.use_initial_notools = use_initial_notools
        self.rules_based_segment = rules_based_segment
        self.llmtext_apiconfig_findings = llmtext_apiconfig_findings
        self.llmtext_apiconfig_code = llmtext_apiconfig_code
        self.debug_i = debug_i


def perception_stats(out, pl: PrintLog):
    # Check if we have findings_checks data
    valid_responses = [
        r[-1].get("findings_checks")
        for k, r in enumerate(out["response_history"])
        if out.get("unexpected_error", [None] * len(out["response_history"]))[k] is None
        and r[-1].get("findings_checks") is not None
    ]

    output_lines = []
    if not valid_responses:
        # --- FALLBACK MODE ---
        data = out["result"]
        # Get counts for True, False, TooAbstract
        counts = pd.Series(data).value_counts()

        # Calculate Micro metrics from the counts
        total = len(data)
        trues = counts.get(True, 0)
        abstracts = counts.get("TooAbstract", 0)

        micro = trues / total if total > 0 else 0
        m100 = micro
        abstract_rate = abstracts / total if total > 0 else 0
        m50 = "-"  # Macro metrics require per-report finding lists

        # Print the table you requested
        df_transposed = counts.to_frame().T
        output_lines.append("Fallback Mode (Result Counts):")
        output_lines.append(df_transposed.to_string(index=False))
    else:
        # --- DETAILED MODE ---
        # 1. Normalize: Only 'True' counts as 1.0, everything else (False, "TooAbstract") is 0.0
        normalized_responses = [
            [1 if val is True else 0 for val in v.values()] for v in valid_responses
        ]

        # 2. Extract all flattened values for Micro metrics
        all_vals = [val for sublist in normalized_responses for val in sublist]

        # 3. Count "TooAbstract"
        total_abstract = sum(
            1
            for v in valid_responses
            for val in v.values()
            if isinstance(val, str) and val == "TooAbstract"
        )

        # 4. Calculate metrics
        passes = [sum(v) / len(v) if v else 1.0 for v in normalized_responses]
        m50 = sum(p >= 0.5 for p in passes) / len(out["response_history"])
        m100 = sum(p >= 1.0 for p in passes) / len(out["response_history"])
        micro = sum(all_vals) / len(all_vals) if all_vals else 0
        abstract_rate = total_abstract / len(all_vals) if all_vals else 0

    output_lines.append("MacroAcc@50, MacroAcc@100, MicroAcc, AbstractRate")
    if isinstance(m50, (int, float)):
        output_lines.append(
            f"{m50:.20f}, {m100:.20f}, {micro:.20f}, {abstract_rate:.20f}"
        )
    else:
        output_lines.append(f"{m50}, {m100}, {micro}, {abstract_rate}")

    for line in output_lines:
        pl.printlog(line, print=True)

    return "\n".join(output_lines)


def perception_main(dataset,
                    pl: PrintLog = PrintLog(),
                    perception_config: Perception_Config=None,
                    parallelize=True,
                    use_antonym=False,
                    debug_i=None,
                    verbose=None):
    effective_verbose = (
        perception_config.verbose
        if getattr(perception_config, "verbose", None) is not None
        else verbose
    )
    if effective_verbose is None:
        effective_verbose = 1
    perception_config.verbose = effective_verbose
    pl.print = effective_verbose > 0
    if debug_i is None and getattr(perception_config, "debug_i", None) is not None:
        debug_i = perception_config.debug_i

    if debug_i is not None:
        # dataset.force_updatelen(len(debug_i)+1)
        processing_input = ((i, x) for i, x in enumerate(dataset) if i in debug_i)
        total_count = len(debug_i)
    else:
        processing_input = enumerate(dataset)
        total_count = len(dataset)

    worker_fn = partial(perception_sample, 
                        llmtext_apiconfig=perception_config.llmtext_apiconfig,
                        llmtext_apiconfig_findings=perception_config.llmtext_apiconfig_findings,
                        llmtext_apiconfig_code=perception_config.llmtext_apiconfig_code,
                        verbose=effective_verbose,
                        use_two_agents=perception_config.use_two_agents,
                        use_initial_singlestep=perception_config.use_initial_singlestep,
                        use_initial_notools=perception_config.use_initial_notools,
                        rules_based_segment=perception_config.rules_based_segment,
                        ecg_channels=dataset.ecg_channels,
                        sampling_frequency=dataset.sampling_frequency,
                        use_antonym=use_antonym,
                        pl=pl)

    print(f"Starting processing with {perception_config.num_workers} workers (Parallel={parallelize})...")

    # 3. Execution
    # Note: Corrected logic so parallelize=True uses the Pool
    if parallelize:
        with multiprocessing.Pool(perception_config.num_workers) as pool:
            results_iterator = pool.imap(worker_fn, processing_input)
            
            # Unpack results
            # Note: We must consume the iterator immediately to populate the variables
            (results, fix_iters, unexpected_error, response_history, 
             ecg_signal, ecg_features_dict, ecg_reasoningtrace) = zip(*tqdm(results_iterator, total=total_count))
    else:
        # Sequential execution for debugging
        results_iterator = (worker_fn(item) for item in processing_input)
        
        (results, fix_iters, unexpected_error, response_history, 
         ecg_signal, ecg_features_dict, ecg_reasoningtrace) = zip(*tqdm(results_iterator, total=total_count))
        
    
    pl.consolidate_logs(delete_originals=True)
    perception_results = {"result": results,
                          "ecg_signal_cleaned": ecg_signal,
                          "ecg_features_dict": ecg_features_dict,
                          "ecg_reasoningtrace_censored": ecg_reasoningtrace,
                          "response_history": response_history,
                          "fix_iters": fix_iters,
                          "unexpected_error": unexpected_error}

    stats_output = perception_stats(perception_results, pl)
    with open(os.path.join(pl.path, "out.txt"), "a") as out_file:
        out_file.write(stats_output)

    if debug_i is None:
        timestamp = datetime.now().strftime("%y-%m-%d-%H:%M")
        pickle.dump(
            perception_results,
            open(os.path.join(pl.path, f"perception_results_{timestamp}.pkl"), "wb"),
        )

    return perception_results


def perception_sample(data_i,
                      llmtext_apiconfig,
                      llmtext_apiconfig_findings=None,
                      llmtext_apiconfig_code=None,
                      verbose: int = 1,
                      use_two_agents: bool = False,
                      use_initial_singlestep: bool = False,
                      use_initial_notools: bool = False,
                      rules_based_segment: bool = False,
                      pl: PrintLog = PrintLog(),  # Received from main
                      ecg_channels: list = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'],
                      sampling_frequency: int = 500,
                      use_antonym: bool = False):
    
    index, data_dict = data_i
    ecg_signal = data_dict["ecg_signal"]
    if use_antonym:
        ecg_reasoningtrace = data_dict["ecg_reasoningtrace_antonym"]
    else:
        ecg_reasoningtrace = data_dict["ecg_reasoningtrace_censored"]
    ecg_features_dict = data_dict["ecg_features_dict"]
    
    pl.set_filename(shard_by_pid=True)
    pl.print = verbose > 0
    
    pl.printlog(f"--- START SAMPLE {index} ---")

    try:
        if rules_based_segment:
            ecg_signal_cleaned, ecg_features_dict = feature_extract(
                ecg_signal,
                ecg_channels=ecg_channels, 
                sampling_frequency=sampling_frequency,
                tolerance=50,
                print_logger=pl
            )
        else:
            ecg_signal_cleaned = clean_full_signal(ecg_signal, fs=sampling_frequency)

        # 2. Agent Initialization
        agent = PerceptionAgent(
            llmtext_apiconfig = llmtext_apiconfig,
            llmtext_apiconfig_findings=llmtext_apiconfig_findings,
            llmtext_apiconfig_code=llmtext_apiconfig_code,
            ecg_channels=ecg_channels,
            print_logger=pl,
            verbose=verbose,
            use_two_agents=use_two_agents,
            use_initial_singlestep=use_initial_singlestep,
            use_initial_notools=use_initial_notools,
        )
        
        for attempt in range(2):
            try:
                result, fix_iters, response_history = agent.perception_mainloop(
                    ecg_reasoningtrace,
                    ecg_signal_cleaned,
                    ecg_features_dict,
                )
                break
            except Exception as e:
                err_msg = str(e).lower()
                if attempt == 0 and "credit balance is too low" in err_msg:
                    pl.printlog(
                        "Low credit balance error detected; retrying in 60 seconds."
                    )
                    time.sleep(60)
                    continue
                raise

        if isinstance(result, str):
            result = result.split("_")[0]
        # result = None, None, None, None, None, None, None
        # response_history, fix_iters = None, 0


        pl.printlog(f"Sample #{index} completed successfully.")
        pl.printlog(f"--- END SAMPLE {index} ---")
        
        return result, fix_iters, None, response_history, ecg_signal_cleaned, ecg_features_dict, ecg_reasoningtrace

    # Unexpected error from pipeline
    except Exception as e:
        pl.printlog(f"Unexpected Error on Sample #{index}: {e}")
        pl.printlog(f"--- END SAMPLE {index} (FAILED) ---")
        return None, None, str(e), None, None, None, None