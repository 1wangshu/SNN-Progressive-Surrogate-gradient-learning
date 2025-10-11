import torch
from torch.utils.data import random_split
from config import ConfigParser
from config import get_training_args
from gesture_data_process import GestureDataset
from net_train import Trainer, SNN_Trainer
from net_model import GestureNet,GestureNet_2, SpeckNet, SCNN
from sinabs.from_torch import from_model
import torchvision


if __name__ == "__main__":
    cfg = get_training_args()

    #generate dataset and split
    # Gesture_Dataset = GestureDataset(cfg.data_dir)
    # train_set, test_set = random_split(Gesture_Dataset, [int(len(Gesture_Dataset)*0.7), int(len(Gesture_Dataset)-int(len(Gesture_Dataset)*0.7))])
    
    #------dataset path-----
    train_aug = torchvision.transforms.Compose([   # data augmentation
        torchvision.transforms.RandomHorizontalFlip(),
        # torchvision.transforms.RandomRotation(15),
        # torchvision.transforms.ToTensor()
    ])
    train_set = GestureDataset(cfg.train_dir, train_aug)
    test_set = GestureDataset(cfg.test_dir)

    #------train CNN------
    # model = GestureNet(cfg)
    # model_train = Trainer(cfg)
    # model_train.train(model, train_set, test_set)

    #------train SCNN------
    model = SpeckNet(cfg)
    input_shape = (2, 128, 128)
    sinabs_model = from_model(model, input_shape=input_shape, add_spiking_output=False, batch_size=64)
    # print(sinabs_model.spiking_model)
    model_train = SNN_Trainer(cfg)
    model_train.train(sinabs_model, train_set, test_set)
