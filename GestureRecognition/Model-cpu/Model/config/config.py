from argparse import Namespace
from typing import NewType
import argparse
import os

ConfigParser = NewType("ConfigParser", Namespace)


"""
Preprocessing command-line args
"""

# data_dir = os.path.join(os.getenv("HOME"), "code/GestureRecognition/gesturedata")
data_dir = os.path.join(os.getenv("HOME"), "code/GestureRecognition/gesturedata/dvs128-test")

def get_data_preprocess_argparser():
    parser = argparse.ArgumentParser(description='ibm-gesture preprocess arguments')

    
    parser.add_argument('--train_dir', type=str, default=os.path.join(data_dir,"train"))
    parser.add_argument('--test_dir', type=str, default=os.path.join(data_dir,"test"))

    # pre_dir = os.path.join(os.getenv("HOME"), "code/GestureRecognition/preprocess_data")
    parser.add_argument('--pre_train_dir', type=str, default=os.path.join(data_dir,"pre_train"))
    parser.add_argument('--pre_test_dir', type=str, default=os.path.join(data_dir,"pre_test"))
    
    parser.add_argument('--time_scale', type=int, default=1000)
    parser.add_argument('--time_window', type=int, default=60000)
    parser.add_argument('--raster_dt', type=int, default=6000)
    parser.add_argument('--spike_count', type=int, default=1000)
    parser.add_argument('--time_overlap_size', type=int, default=6000)
    parser.add_argument('--count_overlap_size', type=int, default=0)
    parser.add_argument('--sample_range', type=int, default=5000)
    parser.add_argument('--make_raster', type=str, default="no")
    parser.add_argument('--slice_by', type=str, default="count", help="time or count")
    return parser


def get_data_preprocess_args():
    args = get_data_preprocess_argparser().parse_args()
    return args


"""
Training command-line args
"""


def get_training_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='ibm-gesture training arguments', add_help=False)
    parser.add_argument('--preprocessed_dir', type=str, default="./generated_data")
    parser.add_argument('--model_save_dir', type=str, default="./pretrained_weights")
    parser.add_argument('--quantize', type=str, default="no")
    parser.add_argument('--use_gpu', type=str, default="yes")
    parser.add_argument('--log_dir', type=str, default="./train_logs")
    parser.add_argument('--n_out', type=int, default=4)
    parser.add_argument('--model_name', type=str, default="speck_net")
    parser.add_argument('--num_epoch', type=int, default=60)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--final_relu', type=str, default="No")
    parser.add_argument('--n_worker', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--use_synoploss', type=str, default="no")
    parser.add_argument('--synop_factor', type=float, default=1e6)
    parser.add_argument('--data_dir', type=str, default="/home/shu/code/GestureRecognition/preprocess_data/mixed")
    parser.add_argument('--train_dir', type=str, default = "/home/wangshu/workspace/code/GestureRecognition/data/gesturedata/pre_train/slice_by_count_count-1000_overlap-0")
    parser.add_argument('--test_dir', type=str, default= "/home/wangshu/workspace/code/GestureRecognition/data/gesturedata/pre_test/slice_by_count_count-1000_overlap-0")
    # parser.add_argument('criterion', type=)
    return parser


def get_training_args():
    args = get_training_argparser().parse_args()
    return args


"""
Validate snn command-line args
"""


def get_snn_validate_argparser():
    parent_argparser = get_training_argparser()
    parser = argparse.ArgumentParser(parents=[parent_argparser, ], description='ibm-gesture snn validate arguments')
    
    parser.add_argument('--weights_path', type=str, 
                        default="/home/shu/code/GestureRecognition/Model/pre-train/SharpKnife_params-60000-synop-76")
    parser.add_argument('--raster_dir', type=str,
                        default="/home/shu/code/GestureRecognition/gesturedata/pre_test/slice_by_time_window-50000_overlap-5000")
    parser.add_argument('--frame_dir', type=str, 
                        default="/home/shu/code/GestureRecognition/gesturedata/pre_test/slice_by_count_count-1000_overlap-0")
    parser.add_argument('--scale_factor', type=float, default=1e1)
    parser.add_argument('--norm_samples', type=int, default=3000)
    parser.add_argument('--norm_weights', type=str, default="yes")
    parser.add_argument('--valid_batch', type=int, default=64)
    parser.add_argument('--valid_type', type=str, default="frame", help="frame or raster shape")
    return parser


def get_snn_validate_args():
    args = get_snn_validate_argparser().parse_args()
    return args
