import os
import random
import numpy as np
import torch


def freeze_seed(seed: int = 42, reproduce: bool = True) -> None:
    # set seed for built-in random module
    random.seed(seed)

    # set seed for numpy
    np.random.seed(seed)

    # set seed for torch
    torch.manual_seed(seed)
    # torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # set seed for cudnn
    if reproduce:
        if torch.backends.cudnn.enabled:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    else:
        if torch.backends.cudnn.enabled:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True

    # Set PYTHONHASHSEED environment variable for reproducibility
    os.environ['PYTHONHASHSEED'] = str(seed)
