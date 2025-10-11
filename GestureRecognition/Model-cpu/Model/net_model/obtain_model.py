from .gesture_net import GestureNet, SpeckNet, SCNN
from config import ConfigParser

def obtain_model(cfg:ConfigParser):
    if cfg.model_name == "GestureNet":
        model = GestureNet(cfg)
    elif cfg.model_name == "SpeckNet":
        model = SpeckNet(cfg)
    return model