from PIL import Image

import torch.utils.data as data
import torch.nn.functional as F

class BaseDataset(data.Dataset):
    def __init__(self):
        super(BaseDataset, self).__init__()
    
    def name(self):
        return "BaseDataset"
    
    def initialize(self, opt):
        pass