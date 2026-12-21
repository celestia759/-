"""
评估指标辅助函数（角色 D 复用）
包含：IoU 计算、F1 计算、推理 FPS 测量、YOLOv5 hub 模型加载与 AP 计算。

说明：角色 B 交付的是原生 YOLOv5 仓库训练的权重，本机通过 torch.hub 本地加载
（与角色 C 端推理路线一致），不使用 ultralytics 的 YOLO() 加载。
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


def load_yolov5_hub(weight_path, repo_path, conf=0.25, iou=0.45):
    """通过 torch.hub 本地加载 YOLOv5 模型。

    参数:
        weight_path: 最佳权重 best.pt 路径
        repo_path: 本地 yolov5-master 源码库路径（含 hubconf.py）
        conf: 置信度阈值
        iou: NMS IoU 阈值
    返回:
        YOLOv5 hub 模型实例（AutoShape），直接调用 model(image) 即可推理。
    """
    import torch
    model = torch.hub.load(
        str(repo_path), "custom",
        path=str(weight_path),
        source="local",
        trust_repo=True,
    )
    model.conf = conf
    model.iou = iou
    return model


def parse_yolo5_df(df):
    """解析 YOLOv5 hub 输出的 DataFrame。

    返回: [(cls_id, confidence, [x1, y1, x2, y2]), ...]
    """
    preds = []
    for _, row in df.iterrows():
        cls_id = int(row["class"])
        conf = float(row["confidence"])
        box = [float(row["xmin"]), float(row["ymin"]),
               float(row["xmax"]), float(row["ymax"])]
        preds.append((cls_id, conf, box))
    return preds


def average_precision(matches, n_gt):
    """根据按置信度降序排列的匹配结果计算单类 AP（全点插值）。

    参数:
        matches: [(confidence, is_tp), ...]，已按 conf 降序
        n_gt: 该类真实框数量
    返回:
        AP（0~1）
    """
    if n_gt == 0:
        return 0.0
    tp = fp = 0
    prec, rec = [], []
    for _, is_tp in matches:
        if is_tp:
            tp += 1
        else:
            fp += 1
        prec.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
        rec.append(tp / n_gt)

    mrec = [0.0] + rec + [1.0]
    mpre = [0.0] + prec + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = [i for i in range(1, len(mrec)) if mrec[i] != mrec[i - 1]]
    ap = sum((mrec[i] - mrec[i - 1]) * mpre[i] for i in idx)
    return ap


def measure_fps(model, image, n_warmup=3, n_runs=30):
    """测量单张图片的推理 FPS（YOLOv5 hub 模型直接调用 model(image)）。

    参数:
        model: YOLOv5 hub 模型实例
        image: 读取好的 BGR 图像（np.ndarray）
        n_warmup: 预热次数（不计入统计，避免首次加载算子带来的耗时）
        n_runs: 正式测速次数，取平均
    返回:
        fps: 每秒推理帧数
        avg_ms: 单张平均耗时(毫秒)
    """
    for _ in range(n_warmup):
        model(image)

    start = time.perf_counter()
    for _ in range(n_runs):
        model(image)
    total = time.perf_counter() - start

    avg_ms = total / n_runs * 1000
    fps = n_runs / total if total > 0 else 0.0
    return round(fps, 2), round(avg_ms, 2)
