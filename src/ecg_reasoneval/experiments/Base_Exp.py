
from ecg_reasoneval.utils.utils import PrintLog
from abc import abstractmethod

class Base_ExpConfig():
    def __init__(self,
                 exp_path,
                 dataset_config,
                 perception_config,
                 deduction_config,
                 verbose=1,
                 ):
        self.dataset_config = dataset_config
        self.perception_config = perception_config
        self.deduction_config = deduction_config

        self.exp_path = exp_path
        self.verbose = verbose
    
    def get_printlogger(self):
        return PrintLog(path=self.exp_path)
    
    @abstractmethod
    def get_dataset(self):
        pass