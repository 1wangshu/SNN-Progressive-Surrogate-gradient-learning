import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from net_model import GestureNet
from config import ConfigParser
from tqdm import tqdm

class Trainer:
    def __init__(self, cfg: ConfigParser) -> None:
        self.cfg = cfg
        self.model = None
        self.train_loader =  None
        self.test_loader = None
        self.device = "cuda:2" if cfg.use_gpu == "yes" else "cpu"
        self.optimizer = None
        self.criterion = nn.CrossEntropyLoss()
        self.lr_scheduler = None
        self.best_acc = 92
        self.use_synoploss = True if self.cfg.use_synoploss == "yes" else False
        self.synop_criterion = None


    def train(self, model: nn.Module, train_set:Dataset, test_set: Dataset):
        
        self.model = model
        self.train_loader = DataLoader(train_set, batch_size=self.cfg.batch, num_workers=self.cfg.n_worker, shuffle=True, drop_last=True)
        self.test_loader = DataLoader(test_set, batch_size=self.cfg.batch, num_workers=self.cfg.n_worker, shuffle=True, drop_last=True)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        self.lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.98)
        # self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max = 20, eta_min=1e-5, last_epoch=-1)

        self.model.to(self.device)
        for epoch in range(self.cfg.num_epoch):   
            self.__train_one_epoch(epoch)
            self.__test_one_epoch(epoch)
            self.lr_scheduler.step()
        print(f"The best accuracy is:{self.best_acc}")
        return


    def __train_one_epoch(self, epoch):
        self.model.train()

        p_bar = tqdm(self.train_loader)
        total_train = 0
        correct_train = 0

        for images, labels in p_bar:

            self.model.zero_grad()
            self.optimizer.zero_grad()

            images, labels = images.to(self.device), labels.to(self.device)
            label_onehot = F.one_hot(labels, 4).float()

            outputs = self.model(images).squeeze()
           
            if isinstance(self.criterion, nn.MSELoss):
                outputs = outputs.to(torch.float32)
                labels = labels.to(torch.float32)
                loss = self.criterion(outputs, label_onehot)
            else:
                loss = self.criterion(outputs, labels)
            p_bar.set_description(f"Epoch:{epoch+1}--train loss:{loss.detach().cpu().numpy()}")
            loss.backward()
            self.optimizer.step()

            # calculate train acc
            _, predict = outputs.detach().cpu().max(1)
            total_train += float(labels.size(0)) 
            correct_train += float(predict.eq(labels.cpu()).sum().item())
        # print(f"total train:{total_train}")
        # print(f"correct train:{correct_train}")
        print(f"Epoch:{epoch+1}--train accuracy of the model on {int(total_train)} samples: %{100 * correct_train / total_train}")
        return


    def __test_one_epoch(self, epoch):
        with torch.no_grad():
            self.model.eval()
            p_bar = tqdm(self.test_loader)
            total_test = 0
            correct_test = 0

            for images, labels in p_bar:
                images, labels = images.to(self.device), labels.to(self.device)
                label_onehot = F.one_hot(labels, 4).float()

                outputs = self.model(images).squeeze()
                

                if isinstance(self.criterion, nn.MSELoss):
                    outputs = outputs.to(torch.float32)
                    labels = labels.to(torch.float32)
                    loss = self.criterion(outputs, label_onehot)
                else:
                    loss = self.criterion(outputs, labels)
                p_bar.set_description(f"Epoch:{epoch+1}--test loss: {loss.detach().cpu().numpy()}")


                _, predict = outputs.cpu().max(1)
                total_test += float(labels.size(0)) 
                correct_test += float(predict.eq(labels.cpu()).sum().item())
        print(f"Epoch:{epoch+1}--test accuracy of the model on {int(total_test)} samples: %{100 * correct_test / total_test}")
        if (100 * correct_test / total_test) > self.best_acc:
            self.best_acc = 100 * correct_test / total_test
            # torch.save(self.model.state_dict(), "/home/wangshu/workspace/code/GestureRecognition/Model/params-1000")
        return


