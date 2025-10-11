import torch
from config import ConfigParser, get_snn_validate_args
from net_model import GestureNet,GestureNet_2, SpeckNet, SCNN
from sinabs.from_torch import from_model
from sinabs import SNNSynOpCounter
from tqdm import tqdm
from gesture_data_process import GestureDataset
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn

def synops_counter(synops_dic):
    dict_items = synops_dic.items()
    synops = []
    for i, (_, value) in enumerate(dict_items):
        synops.append(value["SynOps/s"])
    return (sum(synops))

def valid_frame_like_data(snn_model: nn.Module, data_loader: DataLoader):
  with torch.no_grad():
      snn_model.eval()

      counter = SNNSynOpCounter(model=snn_model.spiking_model)
      p_bar = tqdm(data_loader)
      total_train = 0
      correct_train = 0

      for images, labels in p_bar:
          snn_model.reset_states()
          images, labels = images.to(device), labels.to(device)
          outputs = snn_model(images)

            # calculate test acc
          _, predict = outputs.detach().cpu().max(1)
          total_train += float(labels.size(0)) 
          correct_train += float(predict.eq(labels.cpu()).sum().item())
      print(f"test accuracy of the model on {int(total_train)} frame-like samples: %{100 * correct_train / total_train}")
      synops_dic = counter.get_synops()
      print(synops_dic)
      total_synops_per_second = synops_counter(synops_dic)
      print(f'Power consumption is: {total_synops_per_second * 1e-11 * 1000} mw')


def valid_raster_like_data(snn_model: nn.Module, data_loader: DataLoader, dt=1):
  with torch.no_grad():
    snn_model.eval()

    counter = SNNSynOpCounter(model=snn_model.spiking_model, dt=dt)
    p_bar = tqdm(data_loader)
    total_train = 0
    correct_train = 0

    for images, labels in p_bar:
      snn_model.reset_states()
      images, labels = images.to(device), labels.to(device)   # [batch, time, channel, height, width]
      images = images.reshape((-1, 2, 128, 128))   # [batch*time, channel, height, width]
      outputs = snn_model(images)   # [batch*time, classification]

      # calculate test acc
      outputs = outputs.detach().reshape((cfg.valid_batch, -1, 4)).sum(1, keepdims=False)   # [batch, time, classification] -> [batch, classification]
      _, predict = outputs.max(1)
      total_train += float(labels.size(0)) 
      correct_train += float(predict.eq(labels.cpu()).sum().item())
    print(f"test accuracy of the model on {int(total_train)} raster-like samples: %{100 * correct_train / total_train}")
    synops_dic = counter.get_synops()
    print(synops_dic)
    total_synops_per_second = synops_counter(synops_dic)
    print(f'Power consumption is: {total_synops_per_second * 1e-11 * 1000} mw')



if __name__ == "__main__":
    cfg = get_snn_validate_args()
    use_gpu = "no"
    # device = "cuda:2" if torch.cuda.is_available() else "cpu"
    device = "cuda:0" if use_gpu == "yes" else "cpu"
    # frame-like dataset 
    frame_data_set = GestureDataset(cfg.frame_dir)
    frame_data_loader = DataLoader(frame_data_set, batch_size=cfg.valid_batch, num_workers=0, shuffle=True, drop_last=True)
    #raster-like dataset
    raster_data_set = GestureDataset(cfg.raster_dir)
    raster_data_loader = DataLoader(raster_data_set, batch_size=cfg.valid_batch, num_workers=0, shuffle=True, drop_last=True)


    # load pretrained CNN model and convert it into SNN model
    model = SCNN(cfg)
    model.load_state_dict(torch.load(cfg.weights_path, map_location=torch.device('cpu')))   # cpu-only needs to supplement "map_location
    model = model.to(device)
    input_shape = (2, 128, 128)
    snn_model = from_model(model, input_shape=input_shape, add_spiking_output=True, batch_size=cfg.valid_batch)
    snn_model.to(device)

    # optimize by adjusting weight
    WEIGHT_SCALE = 5
    snn_model.spiking_model[0].weight.data *=  WEIGHT_SCALE

    # valid frame-like shape data
    # if cfg.valid_type == "frame":
    valid_frame_like_data(snn_model, frame_data_loader)
    # else:
      # valid raster-like shape data
    valid_raster_like_data(snn_model, raster_data_loader, dt=5)


    
    
    


