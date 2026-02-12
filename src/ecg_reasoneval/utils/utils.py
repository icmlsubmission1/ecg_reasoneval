from tqdm import tqdm
from datetime import datetime
import os
import glob
import shutil

class PrintLog():
    def __init__(self, path=".", print=True, write=True):
        self.path = path
        os.makedirs(path, exist_ok=True)

        self.print = print
        self.write = write

        self.set_filename()
    
    def set_filename(self, shard_by_pid=False):
        if shard_by_pid:
            self.filename = f"log_worker_{os.getpid()}.txt"
        else:
            self.filename = "log.txt"
    
    def printlog(self, text, print=None, write=None):
        do_print = print if print is not None else self.print
        do_write = write if write is not None else self.write
        
        timestamped_text = f"{datetime.now().strftime('%y/%m/%d %H:%M')} | {text}"

        if do_print:
            tqdm.write(timestamped_text)

        if do_write:
            log_file = os.path.join(self.path, self.filename)
            with open(log_file, "a") as file:
                file.write(timestamped_text + "\n")

    def consolidate_logs(self, delete_originals=True):
        self.set_filename(shard_by_pid=False)
        print(f"Consolidating worker logs from {self.path} into {self.filename}...")
        
        log_files = glob.glob(os.path.join(self.path, "log_worker_*.txt"))
        log_file = os.path.join(self.path, self.filename)
        with open(log_file, "a") as outfile:
            for log_file in tqdm(log_files, desc="Merging logs"):
                worker_name = os.path.basename(log_file)
                outfile.write(f"\n{'-'*20} START OF {worker_name} {'-'*20}\n")
                
                with open(log_file, "r") as infile:
                    shutil.copyfileobj(infile, outfile) # Fast stream copy
                    
                outfile.write(f"\n{'-'*20} END OF {worker_name} {'-'*20}\n")

                if delete_originals:
                    os.remove(log_file)
        
        print("Consolidation complete.")
    