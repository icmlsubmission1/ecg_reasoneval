from ecg_reasoneval.datasets.Custom_Dataset import QoqMed_ECGQA_Dataset
from ecg_reasoneval.datasets.Custom_Dataset import QoqMed_MIMIC_Dataset
from ecg_reasoneval.deduction2.main import Deduction_Config
from ecg_reasoneval.perception1.main import Perception_Config
from ecg_reasoneval.experiments.Base_Exp import Base_ExpConfig
from ecg_reasoneval.paths_config import DIAGNOSIS_DB_GPT_CLAUDE, path_for_exp
from ecg_reasoneval.utils.Base_API import GeminiEmbed_APIConfig, ClaudeText_APIConfig
allqoqmed_expconfigs = {}

allqoqmed_expconfigs["26_1_23_qoq_med_pd_rhythm"] = Base_ExpConfig(
    exp_path=str(path_for_exp("26_1_23_qoq_med_pd_rhythm")),
    dataset_config=QoqMed_ECGQA_Dataset(subset="rhythm"),
    # perception_config = Perception_Config(
    #                                     llmtext_apiconfig=ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
    #                                     num_workers=16,
    #                                     ),
    # deduction_config = None,
    ### 26_1_15_deduct_interact.ipynb
    perception_config=None,
    deduction_config=Deduction_Config(
        llmembed_apiconfig=GeminiEmbed_APIConfig(model_name="gemini-embedding-001"),
        databases=[
            # "original"
            "extraw_claude-opus-4-5_iter1",
            "extstruct_claude-opus-4-5_iter1",
            "extraw_gpt-5.2_iter1",
            "extstruct_gpt-5.2_iter1",
        ],
        diagnosis_db_path=str(DIAGNOSIS_DB_GPT_CLAUDE),
        topk=1,
        num_workers=8,
        labels_subset="rhythm",
    ),
    verbose=1,
)

allqoqmed_expconfigs["26_1_23_qoq_med_pd_form"] = Base_ExpConfig(
    exp_path=str(path_for_exp("26_1_23_qoq_med_pd_form")),
    dataset_config=QoqMed_ECGQA_Dataset(subset="form"),
    # perception_config = Perception_Config(
    #                                     llmtext_apiconfig=ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
    #                                     num_workers=16,
    #                                     ),
    # deduction_config = None,
    ### 26_1_15_deduct_interact.ipynb
    perception_config=None,
    deduction_config=Deduction_Config(
        llmembed_apiconfig=GeminiEmbed_APIConfig(model_name="gemini-embedding-001"),
        databases=[
            # "original"
            "extraw_claude-opus-4-5_iter1",
            "extstruct_claude-opus-4-5_iter1",
            "extraw_gpt-5.2_iter1",
            "extstruct_gpt-5.2_iter1",
        ],
        diagnosis_db_path=str(DIAGNOSIS_DB_GPT_CLAUDE),
        topk=1,
        num_workers=8,
        labels_subset="form",
    ),
    verbose=1,
)

allqoqmed_expconfigs["26_1_23_qoq_med_pd_diag"] = Base_ExpConfig(
    exp_path=str(path_for_exp("26_1_23_qoq_med_pd_diag")),
    dataset_config=QoqMed_ECGQA_Dataset(subset="diag"),
    # perception_config = Perception_Config(
    #                                     llmtext_apiconfig=ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
    #                                     num_workers=16,
    #                                     ),
    # deduction_config = None,
    ### 26_1_15_deduct_interact.ipynb
    perception_config=None,
    deduction_config=Deduction_Config(
        llmembed_apiconfig=GeminiEmbed_APIConfig(model_name="gemini-embedding-001"),
        databases=[
            # "original"
            "extraw_claude-opus-4-5_iter1",
            "extstruct_claude-opus-4-5_iter1",
            "extraw_gpt-5.2_iter1",
            "extstruct_gpt-5.2_iter1",
        ],
        diagnosis_db_path=str(DIAGNOSIS_DB_GPT_CLAUDE),
        topk=1,
        num_workers=8,
        labels_subset="diag",
    ),
    verbose=0,
)


allqoqmed_expconfigs["26_1_25_qoq_med_mimic"] = Base_ExpConfig(
    exp_path=str(path_for_exp("26_1_25_qoq_med_mimic")),
    dataset_config=QoqMed_MIMIC_Dataset(),
    perception_config = Perception_Config(
                                        llmtext_apiconfig=ClaudeText_APIConfig(model_name= "claude-opus-4-5-20251101", max_tokens = 10_000),
                                        num_workers=16,
                                        ),
    deduction_config = None,
    # perception_config=None,
    # deduction_config=Deduction_Config(
    #     llmembed_apiconfig=GeminiEmbed_APIConfig(model_name="gemini-embedding-001"),
    #     databases=[
    #         # "original"
    #         "extraw_claude-opus-4-5_iter1",
    #         "extstruct_claude-opus-4-5_iter1",
    #         "extraw_gpt-5.2_iter1",
    #         "extstruct_gpt-5.2_iter1",
    #     ],
    #     diagnosis_db_path=str(DIAGNOSIS_DB_GPT_CLAUDE),
    #     topk=1,
    #     num_workers=8,
    #     labels_subset="mimic",
    # ),
    verbose=1,
)