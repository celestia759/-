"""公共工具函数：日志、随机种子、路径处理等。"""
import random
import numpy as np


def set_seed(seed: int = 42):
    """固定随机种子，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
