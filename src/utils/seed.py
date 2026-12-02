import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed python, numpy, and torch (CPU+CUDA) RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed) #seeds cuda already
    torch.cuda.manual_seed_all(seed) #harmless but does nothing
