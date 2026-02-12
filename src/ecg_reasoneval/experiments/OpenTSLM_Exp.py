allopentslm_expconfigs = {}


from ecg_reasoneval.experiments.Base_Exp import Base_ExpConfig
from ecg_reasoneval.datasets.Custom_Dataset import OpenTSLM_ECGQA_Dataset, OpenTSLM_MIMICIV_Dataset
from ecg_reasoneval.perception1.main import Perception_Config
from ecg_reasoneval.deduction2.main import Deduction_Config
from ecg_reasoneval.utils.Base_API import GeminiEmbed_APIConfig, GeminiText_APIConfig
from ecg_reasoneval.utils.Base_API import GeminiEmbed_APIConfig, OpenAIText_APIConfig, ClaudeText_APIConfig
from ecg_reasoneval.paths_config import path_for_exp, DIAGNOSIS_DB_GPT_CLAUDE

allopentslm_expconfigs = {}


allopentslm_expconfigs["26_1_25_opentslm_mimic_pd"] = Base_ExpConfig(
    exp_path = str(path_for_exp("26_1_25_opentslm_mimic_pd")),
    dataset_config = OpenTSLM_MIMICIV_Dataset(),
    perception_config = Perception_Config(
                                        llmtext_apiconfig=ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
                                        num_workers=16,
                                        ),
    deduction_config = None,
    ### 26_1_15_deduct_interact.ipynb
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
    verbose=0,
)




allopentslm_expconfigs["26_1_21_opentslm_diag_pd"] = Base_ExpConfig(
    exp_path = str(path_for_exp("26_1_21_opentslm_diag_pd")),
    dataset_config = OpenTSLM_ECGQA_Dataset(subset="diag"),
    # perception_config = None,
    perception_config = Perception_Config(
                                        llmtext_apiconfig=ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
                                        num_workers=16,
                                        ),
    deduction_config = None,
    ### 26_1_15_deduct_interact.ipynb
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
    #                                     labels_subset = "diag",
    #                                     ),
    verbose=0,
)



allopentslm_expconfigs["26_1_21_opentslm_rhythm_pd"] = Base_ExpConfig(
    exp_path = str(path_for_exp("26_1_21_opentslm_rhythm_pd")),
    dataset_config = OpenTSLM_ECGQA_Dataset(subset="rhythm"),
    # perception_config = Perception_Config(
    #                                     llmtext_apiconfig=ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
    #                                     num_workers=16,
    #                                     ),
    # deduction_config = None,
    ### 26_1_15_deduct_interact.ipynb
    perception_config = None,
    deduction_config =  Deduction_Config(llmembed_apiconfig = GeminiEmbed_APIConfig(model_name="gemini-embedding-001"),
                                        databases = [
                                            # "original"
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
    verbose=0,
)



allopentslm_expconfigs["26_1_21_opentslm_form_pd"] = Base_ExpConfig(
    exp_path = str(path_for_exp("26_1_21_opentslm_form_pd")),
    dataset_config = OpenTSLM_ECGQA_Dataset(subset="form"),
    # perception_config = Perception_Config(
    #                                     llmtext_apiconfig=ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
    #                                     num_workers=16,
    #                                     ),
    # deduction_config = None,
    ### 26_1_15_deduct_interact.ipynb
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
    verbose=0,
)


