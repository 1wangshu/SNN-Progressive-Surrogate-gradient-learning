from samnap import samnap
import torch
import torchvision
# from net_model import obtain_model
# from config import get_training_args
# from sinabs.from_torch import from_model
# from net_model import SpeckNet,SCNN
from sinabs.backend.dynapcnn import DynapcnnNetwork
# from torch import nn
# from typing import Tuple
# from abc import abstractmethod, abstractproperty
# from typing import Tuple

# import torch.nn as nn
# from torch.nn import Sequential

# import scnner
from net_model import SharpKnife
from config import ConfigParser
from config import get_snn_validate_args
from sinabs import from_model



# SMD = nn.Sequential(
#             # Core 0
#             nn.Conv2d(
#                 2, 16, kernel_size=(4, 4), stride=(2, 2), padding=(1, 1), bias=False
#             ),  # [16, 64, 64]
#             nn.ReLU(),
#             # Core 1
#             nn.Conv2d(
#                 16, 32, kernel_size=(4, 4), stride=(2, 2), padding=(1, 1), bias=False
#             ),  # [32, 32, 32]
#             nn.ReLU(),
#             # Core 2
#             nn.Conv2d(
#                 32, 32, kernel_size=(4, 4), stride=(2, 2), padding=(1, 1), bias=False
#             ),  # [32, 16, 16]
#             nn.ReLU(),
#             # Core 3
#             nn.Conv2d(
#                 32, 32, kernel_size=(4, 4), stride=(2, 2), padding=(1, 1), bias=False
#             ),  # [32, 8, 8]
#             nn.ReLU(),
#             # Core 4
#             nn.Conv2d(
#                 32, 32, kernel_size=(4, 4), stride=(2, 2), padding=(1, 1), bias=False
#             ),  # [32, 4, 4]
#             nn.ReLU(),
#             # Core 5
#             nn.Conv2d(
#                 32, 64, kernel_size=(4, 4), stride=(1, 1), padding=(0, 0), bias=False
#             ),  # [64, 1, 1]
#             nn.ReLU(),
#             # Core 6
#             nn.Conv2d(
#                 64, 256, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=False
#             ),  # [256, 1, 1]
#             nn.ReLU(),
#             # Core 7
#             nn.Flatten(),
#             nn.Linear(256, out_features=4, bias=False)
#         )


if __name__ == "__main__":
    # model
    cfg = get_snn_validate_args()
    model = SharpKnife(cfg)
    snn_model = from_model(model=model, input_shape=(2,128,128), add_spiking_output=True, batch_size=64)
    # print(snn_model)
    snn_model.load_state_dict(torch.load(cfg.weights_path,map_location=torch.device('cpu')))
    
    device = samnap.connect(model=snn_model.spiking_model)
    device.show()
    _ = input()

    # test network valid
    # dynap_net = DynapcnnNetwork(snn=snn_model, input_shape=(2,128,128), dvs_input=True)
    # config = dynap_net.make_config()
    


    # SMD model
    # input_shape = (2, 128, 128)
    # model = scnner.model.SMD(out_channels=4, snn=True)
    # model.load_state_dict(torch.load("/home/shu/code/GestureRecognition/Model/samnap/demo_data/SMD_I+.st", map_location=torch.device('cpu')), strict = False) 
    # snn_model = from_model(model=model, input_shape=(2,128,128), add_spiking_output=True, batch_size=64)
    # # print(model)
    # device = samnap.connect(model=model)
    # device.show()
    # _ = input()
    
    
