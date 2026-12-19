"""公共预处理函数：训练(B)、部署(C)、评估(D) 必须复用同一套，避免口径不一致。"""
import yaml
from pathlib import Path

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def preprocess_image(image, cfg=None):
    """统一预处理：缩放到输入尺寸、归一化、通道顺序转换。
    具体实现按项目框架补全；训练与推理必须调用本函数。
    """
    if cfg is None:
        cfg = load_config()
    # TODO: resize -> normalize -> to CHW / tensor
    raise NotImplementedError("按项目实际预处理逻辑补全")
