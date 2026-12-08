from ast import literal_eval

from torchvision.transforms import Compose, RandomHorizontalFlip, RandomResizedCrop, RandomVerticalFlip, Resize, ToTensor

from src.config_utils import load_config

yaml_params = load_config()
FINAL_IMAGE_SIZE = yaml_params["FINAL_IMAGE_SIZE"]

if isinstance(FINAL_IMAGE_SIZE, str):
    FINAL_IMAGE_SIZE = literal_eval(FINAL_IMAGE_SIZE)

default_trans = Compose([
    RandomHorizontalFlip(0.5),
    RandomVerticalFlip(0.5),
    RandomResizedCrop(size=FINAL_IMAGE_SIZE, scale=(0.8,1.0), ratio=(0.9,1.1)),
    Resize(FINAL_IMAGE_SIZE),
    ToTensor(),
])

non_trans = Compose([
    Resize(FINAL_IMAGE_SIZE),
    ToTensor(),
])
