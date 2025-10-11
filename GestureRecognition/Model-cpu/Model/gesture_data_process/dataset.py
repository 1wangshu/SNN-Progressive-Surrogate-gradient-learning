import torch
from torch.utils.data import Dataset
from typing import List
import os

class GestureDataset(Dataset):
    """
    Define gesture dataset class
    """

    def __init__(self,  preprocessed_file_path: List[str], transform = None):
        # super().__init__(self,):
        self.files_path = preprocessed_file_path
        # self.file_list = os.listdir(preprocessed_file_path)
        self.file_list = [each for each in os.listdir(preprocessed_file_path) if each.endswith('.pth')]
        self.transform = transform

        # get the label of each frame
        labels = []
        for each_file in self.file_list:
            start_idx = each_file.find('_lb-')+4
            label = each_file[start_idx]
            labels.append(int(label))
        self.labels = labels

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        index_file_path = os.path.join(self.files_path, self.file_list[index])
        file_tensor = torch.load(index_file_path).to(dtype = torch.float)
        if self.transform:
            file_tensor = self.transform(file_tensor)
        label_tensor = torch.tensor(self.labels[index]).long()
        
        return file_tensor, label_tensor

