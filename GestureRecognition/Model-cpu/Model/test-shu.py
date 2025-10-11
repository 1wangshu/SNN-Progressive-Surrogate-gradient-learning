# from config import get_data_preprocess_args
# cfg = get_data_preprocess_args()
# print(cfg.slice_by)
# from net_model import GerstureNet
from config import get_data_preprocess_args
from gesture_data_process import GestureDataset
# from scnner import scnner
# import scnner

# preprocessed_file_path = "/home/shu/code/GestureRecognition/preprocess_data"

# GestureDataset_instance = GestureDataset(preprocessed_file_path)
# test_data, _ = GestureDataset_instance[0]

# cfg = get_data_preprocess_args()
# print(cfg.train_dir)
# test_model = GerstureNet(config)
# print(test_model(test_data).shape)PIP

# aa = 1
# def test():
#     bb = aa + 1
#     print(bb)
# test() 

# load dataset len
# train_dir = "/home/wangshu/workspace/code/GestureRecognition/data/gesturedata/pre_train/slice_by_count_count-300_overlap-0"
# test_dir = "/home/wangshu/workspace/code/GestureRecognition/data/gesturedata/pre_test/slice_by_count_count-300_overlap-0"
# train_set = GestureDataset(train_dir)
# test_set = GestureDataset(test_dir)

# print(len(train_set))
# print(len(test_set))   

# model = scnner.model.SMD(out_channels=4, snn=True)



"""
output image
"""
from ipywidgets import interact
import matplotlib.pyplot as plt
from matplotlib import patches
from gesture_data_process import GestureDataset

label_int2str = {   # calssify dictionary
    0:'hand_clapping',
    1:'right_hand_wave',
    2:'left_hand_wave',
    3:'right_hand_clockwise',
    4:'right_hand_counter_clockwise',
    5:'left_hand_clockwise',
    6:'left_hand_counter_clockwise',
    7:'forearm_roll_forward',
    8:'drums',
    9:'guitar',
    10:'random_other_gestures'
}

dataset2 = GestureDataset("/home/shu/code/master/ibm_gesture_recognition-master/generated_data/window-1000_overlap-0_sample-5000/frame/train")

def show_frame(x):
    # fig, ax = plt.subplots()
    sample = dataset2[x]
    raster, label = sample
    print(label)
    plt.imshow(raster.sum(0))
    plt.title(
        label = f"label : {label_int2str[int(label)]}",
        fontdict={
            # "family":"SimHei"
            "fontweight":"black"
            # "color":"white"
        }
        )
    plt.show()

show_frame(174)
