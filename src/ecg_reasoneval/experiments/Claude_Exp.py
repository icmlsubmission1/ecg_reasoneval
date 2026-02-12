
from ecg_reasoneval.experiments.Base_Exp import Base_ExpConfig
from ecg_reasoneval.datasets.Custom_Dataset import Claude_MIMICIV_Dataset, Claude_ECGQA_Dataset
from ecg_reasoneval.perception1.main import Perception_Config
from ecg_reasoneval.deduction2.main import Deduction_Config
from ecg_reasoneval.utils.Base_API import GeminiEmbed_APIConfig, ClaudeText_APIConfig
from ecg_reasoneval.paths_config import BASELINE_DATA, DIAGNOSIS_DB_GPT_CLAUDE, path_for_exp

allclaude_expconfigs = {}

allclaude_expconfigs["26_1_23_clauderawnums_mimic_pd"] = Base_ExpConfig(
    exp_path = str(path_for_exp("26_1_23_clauderawnums_mimic_pd")),
    dataset_config = Claude_MIMICIV_Dataset(
        data_path=str(
            BASELINE_DATA
            / "clauderawnums"
            / "26-01-23-01-52_claude-opus-4-5-20251101_responses.json"
        )
    ),
    perception_config = None,
    deduction_config =  Deduction_Config(llmembed_apiconfig = GeminiEmbed_APIConfig(model_name="gemini-embedding-001"),
                                        databases = [
                                            "extraw_claude-opus-4-5_iter1", 
                                            "extstruct_claude-opus-4-5_iter1",
                                            "extraw_gpt-5.2_iter1", 
                                            "extstruct_gpt-5.2_iter1"
                                        ],
                                        diagnosis_db_path = str(DIAGNOSIS_DB_GPT_CLAUDE),
                                        topk = 1,
                                        num_workers = 8,
                                        labels_subset = "mimic",
                                        ),
    # perception_config = Perception_Config(
    #                                 llmtext_apiconfig= ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
    #                                 num_workers=16,
    #                                 ),
    # deduction_config = None,
    verbose=0,
)


allclaude_expconfigs["26_1_23_claudeplot_mimic_pd"] = Base_ExpConfig(
    exp_path = str(path_for_exp("26_1_23_claudeplot_mimic_pd")),
    dataset_config = Claude_MIMICIV_Dataset(
        data_path=str(
            BASELINE_DATA
            / "claudeplot"
            / "26-01-28-00-13_claude-opus-4-5-20251101_plotmimic_responses.json"
        )
    ),
    # perception_config = None,
    # deduction_config =  Deduction_Config(llmembed_apiconfig = GeminiEmbed_APIConfig(model_name="gemini-embedding-001"),
    #                                     databases = [
    #                                         # "original"
    #                                         "extraw_claude-opus-4-5_iter1", 
    #                                         "extstruct_claude-opus-4-5_iter1",
    #                                         "extraw_gpt-5.2_iter1", 
    #                                         "extstruct_gpt-5.2_iter1"
    #                                     ],
    #                                     diagnosis_db_path = str(DIAGNOSIS_DB_GPT_CLAUDE),
    #                                     topk = 1,
    #                                     num_workers = 8,
    #                                     labels_subset = "mimic",
    #                                     ),
    perception_config = Perception_Config(
                                    llmtext_apiconfig= ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
                                    num_workers=16,
                                    ),
    deduction_config = None,
    verbose=0,
)



allclaude_expconfigs["26_1_23_clauderawnums_ecgqa_rhythm_pd"] = Base_ExpConfig(
    exp_path = str(path_for_exp("26_1_23_clauderawnums_ecgqa_rhythm_pd")),
    dataset_config = Claude_ECGQA_Dataset(
        subset="rhythm",
        data_path=str(
            BASELINE_DATA
            / "clauderawnums"
            / "26-01-23-22-23_ecgqa_rhythm_claude-opus-4-5-20251101_responses.json"
        ),
    ),
    perception_config = None,
    deduction_config =  Deduction_Config(llmembed_apiconfig = GeminiEmbed_APIConfig(model_name="gemini-embedding-001"),
                                        databases = [
                                            "extraw_claude-opus-4-5_iter1", 
                                            "extstruct_claude-opus-4-5_iter1",
                                            "extraw_gpt-5.2_iter1", 
                                            "extstruct_gpt-5.2_iter1"
                                        ],
                                        diagnosis_db_path = str(DIAGNOSIS_DB_GPT_CLAUDE),
                                        topk = 1,
                                        num_workers = 8,
                                        labels_subset = "rhythm",
                                        ),
    # perception_config = Perception_Config(
    #                                 llmtext_apiconfig= ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
    #                                 num_workers=16,
    #                                 ),
    # deduction_config = None,
    verbose=0,
)


allclaude_expconfigs["26_1_23_clauderawnums_ecgqa_diag_pd"] = Base_ExpConfig(
    exp_path = str(path_for_exp("26_1_23_clauderawnums_ecgqa_diag_pd")),
    dataset_config = Claude_ECGQA_Dataset(
        subset="diag",
        data_path=str(
            BASELINE_DATA
            / "clauderawnums"
            / "26-01-24-01-10_ecgqa_diag_claude-opus-4-5-20251101_responses.json"
        ),
    ),
    perception_config = None,
    deduction_config =  Deduction_Config(llmembed_apiconfig = GeminiEmbed_APIConfig(model_name="gemini-embedding-001"),
                                        databases = [
                                            "extraw_claude-opus-4-5_iter1", 
                                            "extstruct_claude-opus-4-5_iter1",
                                            "extraw_gpt-5.2_iter1", 
                                            "extstruct_gpt-5.2_iter1"
                                        ],
                                        diagnosis_db_path = str(DIAGNOSIS_DB_GPT_CLAUDE),
                                        topk = 1,
                                        num_workers = 8,
                                        labels_subset = "diag",
                                        ),
    # perception_config = Perception_Config(
    #                                 llmtext_apiconfig= ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
    #                                 num_workers=16,
    #                                 ),
    # deduction_config = None,
    verbose=0,
)

allclaude_expconfigs["26_1_23_clauderawnums_ecgqa_form_pd"] = Base_ExpConfig(
    exp_path = str(path_for_exp("26_1_23_clauderawnums_ecgqa_form_pd")),
    dataset_config = Claude_ECGQA_Dataset(
        subset="form",
        data_path=str(
            BASELINE_DATA
            / "clauderawnums"
            / "26-01-24-01-36_ecgqa_form_claude-opus-4-5-20251101_responses.json"
        ),
    ),
    perception_config = None,
    deduction_config =  Deduction_Config(llmembed_apiconfig = GeminiEmbed_APIConfig(model_name="gemini-embedding-001"),
                                        databases = [
                                            "extraw_claude-opus-4-5_iter1", 
                                            "extstruct_claude-opus-4-5_iter1",
                                            "extraw_gpt-5.2_iter1", 
                                            "extstruct_gpt-5.2_iter1"
                                        ],
                                        diagnosis_db_path = str(DIAGNOSIS_DB_GPT_CLAUDE),
                                        topk = 1,
                                        num_workers = 8,
                                        labels_subset = "form",
                                        ),
    # perception_config = Perception_Config(
    #                                 llmtext_apiconfig= ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
    #                                 num_workers=16,
    #                                 ),
    # deduction_config = None,
    verbose=0,
)


allclaude_expconfigs["26_1_27_claudeplot_ecgqa_rhythm_pd"] = Base_ExpConfig(
    exp_path = str(path_for_exp("26_1_27_claudeplot_ecgqa_rhythm_pd")),
    dataset_config = Claude_ECGQA_Dataset(
        subset="rhythm",
        data_path=str(
            BASELINE_DATA
            / "claudeplot"
            / "26-01-27-15-43_ecgqa_rhythm_claude-opus-4-5-20251101PLOT_responses.json"
        ),
    ),
    # perception_config = None,
    # deduction_config =  Deduction_Config(llmembed_apiconfig = GeminiEmbed_APIConfig(model_name="gemini-embedding-001"),
    #                                     databases = [
    #                                         # "original"
    #                                         "extraw_claude-opus-4-5_iter1", 
    #                                         "extstruct_claude-opus-4-5_iter1",
    #                                         "extraw_gpt-5.2_iter1", 
    #                                         "extstruct_gpt-5.2_iter1"
    #                                     ],
    #                                     diagnosis_db_path = str(DIAGNOSIS_DB_GPT_CLAUDE),
    #                                     topk = 1,
    #                                     num_workers = 8,
    #                                     labels_subset = "rhythm",
    #                                     ),
    perception_config = Perception_Config(
                                    llmtext_apiconfig= ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
                                    num_workers=4,
                                    ),
    deduction_config = None,
    verbose=0,
)


allclaude_expconfigs["26_1_23_claudeplot_ecgqa_diag_pd"] = Base_ExpConfig(
    exp_path = str(path_for_exp("26_1_23_claudeplot_ecgqa_diag_pd")),
    dataset_config = Claude_ECGQA_Dataset(
        subset="diag",
        data_path=str(
            BASELINE_DATA
            / "claudeplot"
            / "26-01-27-21-36_ecgqa_diag_claude-opus-4-5-20251101PLOT_responses.json"
        ),
    ),
    perception_config = None,
    deduction_config =  Deduction_Config(llmembed_apiconfig = GeminiEmbed_APIConfig(model_name="gemini-embedding-001"),
                                        databases = [
                                            "extraw_claude-opus-4-5_iter1", 
                                            "extstruct_claude-opus-4-5_iter1",
                                            "extraw_gpt-5.2_iter1", 
                                            "extstruct_gpt-5.2_iter1"
                                        ],
                                        diagnosis_db_path = str(DIAGNOSIS_DB_GPT_CLAUDE),
                                        topk = 1,
                                        num_workers = 8,
                                        labels_subset = "diag",
                                        ),
    # perception_config = Perception_Config(
    #                                 llmtext_apiconfig= ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
    #                                 num_workers=16,
    #                                 ),
    # deduction_config = None,
    verbose=0,
)

allclaude_expconfigs["26_1_23_claudeplot_ecgqa_form_pd"] = Base_ExpConfig(
    exp_path = str(path_for_exp("26_1_23_claudeplot_ecgqa_form_pd")),
    dataset_config = Claude_ECGQA_Dataset(
        subset="form",
        data_path=str(
            BASELINE_DATA
            / "claudeplot"
            / "26-01-27-18-00_ecgqa_form_claude-opus-4-5-20251101PLOT_responses.json"
        ),
    ),
    # perception_config = None,
    # deduction_config =  Deduction_Config(llmembed_apiconfig = GeminiEmbed_APIConfig(model_name="gemini-embedding-001"),
    #                                     databases = [
    #                                         # "original"
    #                                         "extraw_claude-opus-4-5_iter1", 
    #                                         "extstruct_claude-opus-4-5_iter1",
    #                                         "extraw_gpt-5.2_iter1", 
    #                                         "extstruct_gpt-5.2_iter1"
    #                                     ],
    #                                     diagnosis_db_path = str(DIAGNOSIS_DB_GPT_CLAUDE),
    #                                     topk = 1,
    #                                     num_workers = 8,
    #                                     labels_subset = "form",
    #                                     ),
    perception_config = Perception_Config(
                                    llmtext_apiconfig= ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
                                    num_workers=4,
                                    ),
    deduction_config = None,
    verbose=0,
)
