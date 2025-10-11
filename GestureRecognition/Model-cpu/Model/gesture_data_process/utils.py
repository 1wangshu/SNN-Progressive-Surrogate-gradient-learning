import torch
import numpy as np
import pandas as pd
import os
import aermanager
from aermanager.aerparser import load_events_from_file
from aermanager.parsers import parse_dvs_128
from aermanager.dataset_generator import gen_dataset_from_folders
from aermanager.preprocess import slice_by_time, slice_by_count, accumulate_frames, create_raster_from_xytp
import typing
from typing import List, Tuple
from config import ConfigParser
from tqdm import tqdm


label_str2int = {   # calssify dictionary
    'other_gesture': 0,
    'rock': 1,
    'scissor': 2,
    'paper': 3
}


def read_events_from_bin(file_path: str) -> np.ndarray:
    """
    Read events from the recorded .bin file

    Args:
        file_path: the bin file dir

    Returns:
        numpy structured array
    """
    filename = open(file_path,"r")
    dtype = np.dtype([("x", "u4"), ("y", "u4"), ("p", "u4"), ("t", "u4")])   # create structured data type
    data = np.fromfile(filename, dtype)   # save data for corresponding type

    events_struct = [("x", np.uint16), ("y", np.uint16), ("t", np.uint64), ("p", bool)]   # make structured array
    events =  np.fromiter(zip(data['x'], data['y'], data['t'], data['p']), dtype = events_struct)
    
    return events


def parse_csv(csv_path: str) -> List[tuple]:
    """
    Parse the annotation of the .bin file from its correlated .csv file
    :param csv_path: the csv file
    :return: a list contain the annotation, each element in this list is a 3-tuple
    (class, start_time, end_time)
    """
    csv_df = pd.read_csv(csv_path)
    annotation = []
    for _, data in csv_df.iterrows():
        cls_lb = int(data['classification'])  
        start = int(data['startIdx'])  # start index
        end = int(data['endIdx'])  # end index
        annotation.append((cls_lb, start, end))
    return annotation

def parse_csv_dvs128(csv_path: str) -> List[tuple]:
    csv_df = pd.read_csv(csv_path)
    annotation = []
    for _, data in csv_df.iterrows():
        cls_lb = int(data['class']-1)  
        start = int(data['startTime_usec'])  # start index
        end = int(data['endTime_usec'])  # end index
        annotation.append((cls_lb, start, end))
    return annotation


def extract_from_metadata(data_path: str, csv_path: str, cfg: ConfigParser): 
    """
    Obtain from meta data and preprocess.
    :including:data process, slice data and accumulat to frame.
    :return: tensor_list(List[tensor]) and label_list(List)
    """
    # read events and annotation
    data_file = read_events_from_bin(data_path)   # load events: nd array
    annotation = parse_csv(csv_path)   # load csv
    # data_len = len(annotation)
   
    tensor_list = []
    labels_list = []

    # split data according to its annotation
    for cls_lb, start_index, end_index in annotation:
        events_selected = data_file[start_index: end_index]   # each evnts stream for a label in given file

        if cfg.slice_by == 'time':
            events_sliced = slice_by_time(events_selected, time_window = cfg.time_window, overlap=cfg.time_overlap_size)
        elif cfg.slice_by == 'count':
            events_sliced = slice_by_count(events_selected, spike_count = cfg.spike_count,overlap=cfg.count_overlap_size)
        else:
            raise ValueError(f'--slice_by only accepts "time" or "count", but got {cfg.slice_by}！')

        for one_slice in events_sliced:
            if cfg.make_raster == "yes":
                raster = create_raster_from_xytp(one_slice, dt = cfg.raster_dt, bins_x = range(128+1), bins_y= range(128+1))
                raster = raster.astype('int8')
                slice_data = torch.tensor(raster)
            else:
                frame = accumulate_frames([one_slice], bins_x = range(128+1), bins_y= range(128+1))
                frame = frame.astype('int16')   #nd array: 1, 2. 128, 128
                slice_data = torch.tensor(frame).squeeze(0)   # tensor: 2, 128, 128
            tensor_list.append(slice_data)
            labels_list.append(cls_lb)
    return tensor_list, labels_list

def get_file_paths(dir: str) -> List[str]:
    """
    Get path of each file for given folder
    :return: a iterable object of 2 elements: list[bin_path, csv_path]
    """
    bin_files = [each for each in os.listdir(dir) if each.endswith('.aedat')]
    bin_paths = [os.path.join(dir, each) for each in bin_files]
    csv_paths = [each.replace('.bin', '.csv') for each in bin_paths]
    paths = list(map(list, zip(*[bin_paths, csv_paths])))   # transpose matrix 
    # paths = list(zip(bin_paths, csv_paths))
    return paths


def process_data_and_save(file_dir: str, save_dir: str, cfg: ConfigParser):
    """
    Process metadata from file_dir and save in given dir.
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    file_path = get_file_paths(file_dir)

    p_bar = tqdm(file_path)

    for bin_path, csv_path in p_bar:
        print(bin_path)
        print(csv_path)
        tensor_list, label_list = extract_from_metadata(bin_path, csv_path, cfg)
        str_file_idx = os.path.splitext(os.path.basename(bin_path))[0]
        data_num = range(len(tensor_list))
        
        for tensor, label, data_idx in zip(tensor_list, label_list, data_num):
            str_data_idx = str(data_idx).zfill(3)
            save_name = f"{str_file_idx}_{str_data_idx}_lb-{label}.pth"
            save_path = os.path.join(save_dir, save_name)
            torch.save(tensor, save_path)
        p_bar.set_description(str_file_idx)
    print(f'Successfully preprocessed and save data in such directory: {save_dir}!')
    return

