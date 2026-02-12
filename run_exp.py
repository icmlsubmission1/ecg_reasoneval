import argparse

from ecg_reasoneval.experiments.OpenTSLM_Exp import allopentslm_expconfigs
from ecg_reasoneval.experiments.Claude_Exp import allclaude_expconfigs
from ecg_reasoneval.experiments.QoQMed_Exp import allqoqmed_expconfigs
from ecg_reasoneval.perception1.main import perception_main
from ecg_reasoneval.deduction2.main import deduction_main


all_expconfigs = {
    **allopentslm_expconfigs,
    **allclaude_expconfigs,
    **allqoqmed_expconfigs,
}


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", help="Select specific config from experiments/configs/",
                        type=str)
    args = parser.parse_args()


    config_names = [args.config] if args.config else ["26_1_21_opentslm_form_pd"]
    for CONFIGFILE in config_names:
        config = all_expconfigs[CONFIGFILE]

        pl = config.get_printlogger()
        
        if config.perception_config is not None:
            perception_main(dataset=config.dataset_config, 
                            perception_config=config.perception_config,
                            pl=pl,
                            verbose=config.verbose,
                            )
        if config.deduction_config is not None:
            deduction_main(dataset=config.dataset_config, 
                        deduction_config=config.deduction_config,
                        pl=pl,
                        verbose=config.verbose,
                        )
        
        print(f"Finished config: {CONFIGFILE}")
