"""
评估指标辅助函数（角色 D 复用）
包含：IoU 计算、F1 计算、推理 FPS 测量。
"""
import time
import numpy as np


def iou(box1, box2):
    """计算两个 xyxy 框的 IoU。

    box1/box2: [x1, y1, x2, y2]
    返回: 0~1 之间的交并比
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def f1_score(precision, recall):
    """由精确率 P 和召回率 R 计算 F1-Score。P、R 为 0 时返回 0，避免除零。"""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def measure_fps(model, image, n_warmup=3, n_runs=30):
    """测量单张图片的推理 FPS。

    参数:
        model: YOLO 模型实例
        image: 读取好的 BGR 图像（np.ndarray）
        n_warmup: 预热次数（不计入统计，避免首次加载算子带来的耗时）
        n_runs: 正式测速次数，取平均
    返回:
        fps: 每秒推理帧数
        avg_ms: 单张平均耗时(毫秒)
    """
    # 预热
    for _ in range(n_warmup):
        model.predict(image, verbose=False)

    # 正式测速
    start = time.perf_counter()
    for _ in range(n_runs):
        model.predict(image, verbose=False)
    total = time.perf_counter() - start

    avg_ms = total / n_runs * 1000
    fps = n_runs / total if total > 0 else 0.0
    return round(fps, 2), round(avg_ms, 2)
