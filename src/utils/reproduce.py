import numpy as np
import torch
import random

def reproduce(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)