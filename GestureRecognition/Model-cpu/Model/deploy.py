from samnap import samnap
import torch
from net_model import obtain_model
from config import get_training_args, get_snn_validate_args
from sinabs.from_torch import from_model
from net_model import SpeckNet,SCNN, SharpKnife

if __name__ == "__main__":
    cfg = get_snn_validate_args()

    # device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # state_dict = torch.load("/home/shu/code/GestureRecognition/Model/pre-train/SharpKnife_params-50000", map_location=torch.device('cpu'))
    # new_dict = {}
    # for key, value in state_dict.items():
    #     # print(key)
    #     if key.endswith('Spiking output.v_mem'):
    #         new_dict[key.replace('Spiking output.v_mem','spike_output.v_mem')] = value
    #     else:
    #         new_dict[key] = value

    # # model
    model = SharpKnife(cfg)
    input_shape = (2, 128, 128)
    snn_model = from_model(model, input_shape=input_shape, add_spiking_output=True, batch_size=64)
    snn_model.load_state_dict(torch.load(cfg.weights_path,map_location=torch.device('cpu')))
  

    # print(snn_model)
    device = samnap.connect(model=snn_model.spiking_model)
    device.show()
    _ = input()
