import torch
import torch.nn as nn
import sinabs.layers as sl
from sinabs.layers import NeuromorphicReLU
from config import ConfigParser

class GestureNet(nn.Module):
    def __init__(self, cfg:ConfigParser):
        super().__init__()

        model = [   
            # layer0   [2, 128, 128]
            nn.Conv2d(2, 40, kernel_size=(5,5), stride=(1,1), padding=(2,2)),   #[40, 128, 128]
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,2)),   # [40, 64, 64]
            # layer1
            nn.Conv2d(40, 40, kernel_size=(5,5), stride=(1,1), padding=(2,2)),   #[40, 64, 64]
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(2,2)),   # [40, 32, 32]
            # layer2
            nn.Conv2d(40, 40, kernel_size=(5,5), stride=(1,1), padding=(2,2)),   #[40, 32, 32]
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(2,2)),   # [40, 16, 16]
            # layer3
            nn.Conv2d(40, 40, kernel_size=(5,5), stride=(1,1), padding=(2,2)),   #[40, 16, 16]
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(2,2)),   # [40, 8, 8]
            # layer4 Global AvgPool
            nn.Conv2d(40, 4, kernel_size=(5,5), stride=(1,1), padding=(2,2)),   #[40, 8, 8]
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(8,8)),   # [4, 1, 1]
        ]
        if cfg.final_relu == "yes":
            model.append(nn.ReLU())
        self.main = nn.Sequential(*model)
        # self._init_weight()

    def forward(self, x):
        return self.main(x)




class GestureNet_2(nn.Module):
    def __init__(self, cfg:ConfigParser):
        super().__init__()

        model = [   
            # layer0   [2, 128, 128]
            nn.Conv2d(2, 32, kernel_size=(5,5), stride=(1,1), padding=(2,2)),   #[32, 128, 128]
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(2,2)),   # [40, 64, 64]
            # layer1
            nn.Conv2d(32, 32, kernel_size=(5,5), stride=(1,1), padding=(2,2)),   #[40, 64, 64]
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(2,2)),   # [40, 32, 32]
            # layer2
            nn.Conv2d(32, 32, kernel_size=(5,5), stride=(1,1), padding=(2,2)),   #[40, 32, 32]
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(2,2)),   # [40, 16, 16]
            # layer3
            nn.Conv2d(32, 32, kernel_size=(5,5), stride=(1,1), padding=(2,2)),   #[40, 16, 16]
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(2,2)),   # [40, 8, 8]
            # layer4 fully-connected
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(32*8*8, 256, bias = True),
            # layer5
            nn.Dropout(0.5),
            nn.Linear(256, 4, bias = True)
        ]
        if cfg.final_relu == "yes":
            model.append(nn.ReLU())
        self.main = nn.Sequential(*model)
        # self._init_weight()

    def forward(self, x):
        return self.main(x)


class SpeckNet(nn.Sequential):
    def __init__(self, cfg: ConfigParser):
        super().__init__()
        quantize = True if cfg.quantize == "yes" else False

        # model = [
        #     # layer0
        #     nn.Conv2d(2, 16, kernel_size=(2,2), stride=(2,2), padding=(0,0), bias=False),   #[16, 64, 64]
        #     NeuromorphicReLU(quantize=quantize, fanout=144),
        #     #layer1
        #     nn.Conv2d(16, 16, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[16, 64, 64]
        #     NeuromorphicReLU(quantize=quantize, fanout=288),
        #     nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[16, 32, 32]
        #     #layer2
        #     nn.Conv2d(16, 32, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[32, 32, 32]
        #     NeuromorphicReLU(quantize=quantize, fanout=288),
        #     nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[32, 16, 16]
        #     #layer3
        #     nn.Conv2d(32, 32, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[32, 16, 16]
        #     NeuromorphicReLU(quantize=quantize, fanout=576),
        #     nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[32, 8, 8]
        #     #layer4
        #     nn.Conv2d(32, 64, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[64, 8, 8]
        #     NeuromorphicReLU(quantize=quantize, fanout=576),
        #     nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[64, 4, 4]
        #     #layer5
        #     nn.Conv2d(64, 64, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[64, 4, 4]
        #     NeuromorphicReLU(quantize=quantize, fanout=1024),
        #     nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[64, 2, 2]
        #     #layer6
        #     nn.Dropout2d(0.5),
        #     nn.Conv2d(64, 256, kernel_size=(2, 2), padding=(0, 0), bias=False),   #[256, 1 ,1]
        #     NeuromorphicReLU(quantize=quantize, fanout=128),
        #     #layer7
        #     nn.Dropout2d(0.5),
        #     nn.Conv2d(256, 128, kernel_size=(1, 1), padding=(0, 0), bias=False),    #[128, 1, 1]
        #     NeuromorphicReLU(quantize=quantize, fanout=4),
        #     #layer8
        #     nn.Conv2d(128, cfg.n_out, kernel_size=(1, 1), padding=(0, 0), bias=False),   #[4, 1, 1]
        # ]
        # if cfg.final_relu:
        #     model.append(NeuromorphicReLU(quantize=quantize, fanout=0))
        # model.append(nn.Flatten())
        # self.main = nn.Sequential(*model)
        # self._init_weight()

        # self.main = nn.Sequential(
        #     # layer0
        #     nn.Conv2d(2, 16, kernel_size=(2,2), stride=(2,2), padding=(0,0), bias=False),   #[16, 64, 64]
        #     NeuromorphicReLU(quantize=quantize, fanout=144),
        #     #layer1
        #     nn.Conv2d(16, 16, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[16, 64, 64]
        #     NeuromorphicReLU(quantize=quantize, fanout=288),
        #     nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[16, 32, 32]
        #     #layer2
        #     nn.Conv2d(16, 32, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[32, 32, 32]
        #     NeuromorphicReLU(quantize=quantize, fanout=288),
        #     nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[32, 16, 16]
        #     #layer3
        #     nn.Conv2d(32, 32, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[32, 16, 16]
        #     NeuromorphicReLU(quantize=quantize, fanout=576),
        #     nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[32, 8, 8]
        #     #layer4
        #     nn.Conv2d(32, 64, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[64, 8, 8]
        #     NeuromorphicReLU(quantize=quantize, fanout=576),
        #     nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[64, 4, 4]
        #     #layer5
        #     nn.Conv2d(64, 64, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[64, 4, 4]
        #     NeuromorphicReLU(quantize=quantize, fanout=1024),
        #     nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[64, 2, 2]
        #     #layer6
        #     nn.Dropout2d(0.5),
        #     nn.Conv2d(64, 256, kernel_size=(2, 2), padding=(0, 0), bias=False),   #[256, 1 ,1]
        #     NeuromorphicReLU(quantize=quantize, fanout=128),
        #     #layer7
        #     nn.Dropout2d(0.5),
        #     nn.Conv2d(256, 128, kernel_size=(1, 1), padding=(0, 0), bias=False),    #[128, 1, 1]
        #     NeuromorphicReLU(quantize=quantize, fanout=4),
        #     #layer8
        #     nn.Conv2d(128, cfg.n_out, kernel_size=(1, 1), padding=(0, 0), bias=False),   #[4, 1, 1]
        #     nn.Flatten(),
        #     NeuromorphicReLU(quantize=quantize, fanout=0)
        # )
        lyrs = [
            # layer0
            nn.Conv2d(2, 16, kernel_size=(2,2), stride=(2,2), padding=(0,0), bias=False),   #[16, 64, 64]
            NeuromorphicReLU(quantize=quantize, fanout=144),
            #layer1
            nn.Conv2d(16, 16, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[16, 64, 64]
            NeuromorphicReLU(quantize=quantize, fanout=288),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[16, 32, 32]
            #layer2
            nn.Conv2d(16, 32, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[32, 32, 32]
            NeuromorphicReLU(quantize=quantize, fanout=288),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[32, 16, 16]
            #layer3
            nn.Conv2d(32, 32, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[32, 16, 16]
            NeuromorphicReLU(quantize=quantize, fanout=576),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[32, 8, 8]
            #layer4
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[64, 8, 8]
            NeuromorphicReLU(quantize=quantize, fanout=576),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[64, 4, 4]
            #layer5
            nn.Conv2d(64, 64, kernel_size=(3, 3), padding=(1, 1), bias=False),   #[64, 4, 4]
            NeuromorphicReLU(quantize=quantize, fanout=1024),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),   #[64, 2, 2]
            #layer6
            nn.Dropout2d(0.5),
            nn.Conv2d(64, 256, kernel_size=(2, 2), padding=(0, 0), bias=False),   #[256, 1 ,1]
            NeuromorphicReLU(quantize=quantize, fanout=128),
            #layer7
            nn.Dropout2d(0.5),
            nn.Conv2d(256, 128, kernel_size=(1, 1), padding=(0, 0), bias=False),    #[128, 1, 1]
            NeuromorphicReLU(quantize=quantize, fanout=4),
            #layer8
            nn.Conv2d(128, cfg.n_out, kernel_size=(1, 1), padding=(0, 0), bias=False),   #[4, 1, 1]
            nn.Flatten(),
            nn.Linear(128, 4),
            NeuromorphicReLU(quantize=quantize, fanout=0)
        ]
        super().__init__(*lyrs)
        self._init_weight()

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight.data)
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight.data)





class SCNN(nn.Sequential):
    def __init__(self, cfg:ConfigParser):
        super().__init__()

        lyrs = [
            # layer 0
            nn.Conv2d(2, 8, kernel_size=(5,5), stride=(2,2), padding=(2,2), bias=False),   #[40, 64, 64]
            nn.ReLU(),
            # nn.AvgPool2d(kernel_size=(2,2)),   # [40, 64, 64]
            # layer1
            nn.Conv2d(8, 32, kernel_size=(5,5), stride=(2,2), padding=(2,2), bias=False),   #[40, 32, 32]
            nn.ReLU(),
            # nn.AvgPool2d(kernel_size=(2,2)),   # [40, 32, 32]
            # # layer2
            nn.Conv2d(32, 16, kernel_size=(5,5), stride=(2,2), padding=(2,2), bias=False),   #[32, 16, 16]
            nn.ReLU(),
            # nn.AvgPool2d(kernel_size=(2,2)),   # [32, 16, 16]
            # # layer3
            nn.Conv2d(16, 8, kernel_size=(5,5), stride=(2,2), padding=(2,2), bias=False),   #[8, 4, 4]
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(2,2)),   # [8, 4, 4]
            # #layer 4
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(8*4*4, 100, bias=False),
            nn.ReLU(),
            #layer 5
            nn.Dropout(0.5),
            nn.Linear(100, 4, bias=False),
            nn.ReLU()
        ]
        super().__init__(*lyrs)
        self._init_weight()

    # def forward(self, x):
    #     return self.main(x)

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight.data)
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight.data)


class SharpKnife(nn.Sequential):
    def __init__(self, cfg:ConfigParser):
        super().__init__()

        lyrs = [
            # """Core 1"""
            nn.Conv2d(
                2, 8, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2), bias=False
            ),  # 16,64,64
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),  # 16, 32, 32
            # """Core 2"""
            nn.Conv2d(
                8, 8, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False
            ),  # 16, 32, 32
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),  # 8x16x16
            # """Core 3"""
            nn.Dropout2d(0.2),
            nn.Conv2d(
                8, 8, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False
            ),  # 16, 8, 8
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)),
            # """Final"""
            # nn.Dropout2d(0.2),
            nn.Flatten(),
            nn.Linear(8 * 8 * 8, out_features=4, bias=False)
        ]
        super().__init__(*lyrs)
        self._init_weight()

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight.data)
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight.data)