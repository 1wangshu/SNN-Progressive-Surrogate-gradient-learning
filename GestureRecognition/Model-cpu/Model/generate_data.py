from gesture_data_process import process_data_and_save
from gesture_data_process import get_file_paths
from config import get_data_preprocess_args
from config import ConfigParser
import os

def generate_data(cfg: ConfigParser, set: str):
    if cfg.slice_by == "time":
        sub_save_dir = f"slice_by_{cfg.slice_by}_window-{cfg.time_window}_overlap-{cfg.time_overlap_size}"
    elif cfg.slice_by == "count":
        sub_save_dir = f"slice_by_{cfg.slice_by}_count-{cfg.spike_count}_overlap-{cfg.count_overlap_size}"

    if set == "train":
        file_dir = cfg.train_dir
        save_dir = os.path.join(cfg.pre_train_dir, sub_save_dir)
    else:
        file_dir = cfg.test_dir
        save_dir = os.path.join(cfg.pre_test_dir, sub_save_dir)

    process_data_and_save(file_dir, save_dir, cfg)


if __name__ == "__main__":
    cfg = get_data_preprocess_args()
    generate_data(cfg, "train")
    # generate_data(cfg, "test")
