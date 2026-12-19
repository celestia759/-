"""
角色 D：模型评估主脚本（YOLOv8）
评估指标：mAP@0.5、mAP@0.5:0.95、Precision、Recall、F1-Score、推理速度 FPS。

运行前准备：
  1. 已安装依赖：pip install ultralytics pandas pyyaml opencv-python
  2. 角色A 提供数据集 data.yaml（路径见 shared/config.yaml -> data.data_yaml）
  3. 角色B 提供训练权重（路径见 shared/config.yaml -> model.weight）

用法：
  python role_d_eval_docs/metrics/eval_model.py
"""
import json
import csv
import random
from pathlib import Path

import yaml
import cv2

from ultralytics import YOLO

from metrics_utils import f1_score, measure_f1

# 路径定位：本文件位于 role_d_eval_docs/metrics/，项目根目录在上两级
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "shared" / "config.yaml"
OUTPUT_DIR = ROOT / "role_d_eval_docs" / "metrics"


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def pick_test_image(data_yaml: Path) -> Path:
    """从 data.yaml 的 test 划分里随机取一张图片，用于 FPS 测速。"""
    with open(data_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    test_dir = data.get("test")
    if test_dir is None:
        raise ValueError("data.yaml 中未配置 test 划分，请角色A 补充。")
    test_dir = Path(test_dir)
    if not test_dir.is_absolute():
        test_dir = ROOT / test_dir
    images = list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"测试集目录下未找到图片：{test_dir}")
    return random.choice(images)


def main():
    cfg = load_config()
    class_names = cfg["classes"]
    conf = cfg["inference"]["conf_threshold"]
    iou = cfg["inference"]["nms_threshold"]

    data_yaml = ROOT / cfg["data"]["data_yaml"]
    weight_path = ROOT / cfg["model"]["weight"]

    # TODO(对接角色B): 权重文件由 B 训练产出；若文件名/路径不同，改 shared/config.yaml -> model.weight
    if not weight_path.exists():
        raise FileNotFoundError(f"未找到模型权重：{weight_path}，请等待角色B 提供。")
    if not data_yaml.exists():
        raise FileNotFoundError(f"未找到数据集配置：{data_yaml}，请等待角色A 提供。")

    # 1. 加载模型并在 test 划分上验证
    model = YOLO(str(weight_path))
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        conf=conf,
        iou=iou,
        verbose=True,
    )

    box = metrics.box
    # 整体指标
    map50 = float(getattr(box, "map50", 0.0))
    map95 = float(getattr(box, "map", 0.0))
    precision = float(getattr(box, "mp", 0.0))
    recall = float(getattr(box, "mr", 0.0))
    f1 = f1_score(precision, recall)

    # 逐类别指标（ultralytics 提供 per-class 数组）
    per_class = []
    p_arr = getattr(box, "p", [])
    r_arr = getattr(box, "r", [])
    f1_arr = getattr(box, "f1", [])
    for idx, name in enumerate(class_names):
        p = float(p_arr[idx]) if idx < len(p_arr) else 0.0
        r = float(r_arr[idx]) if idx < len(r_arr) else 0.0
        f = float(f1_arr[idx]) if idx < len(f1_arr) else f1_score(p, r)
        per_class.append({"class": name, "precision": round(p, 4),
                          "recall": round(r, 4), "f1": round(f, 4)})

    # 2. 推理速度 FPS（在测试集随机一张图上测速）
    test_img_path = pick_test_image(data_yaml)
    img = cv2.imread(str(test_img_path))
    fps, avg_ms = measure_fps(model, img)

    # 3. 汇总结果并落盘
    results = {
        "model_weight": str(weight_path),
        "dataset": str(data_yaml),
        "classes": class_names,
        "conf_threshold": conf,
        "nms_threshold": iou,
        "overall": {
            "mAP@0.5": round(map50, 4),
            "mAP@0.5:0.95": round(map95, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "fps": fps,
            "inference_ms_per_image": avg_ms,
        },
        "per_class": per_class,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 同时导出一份 CSV，方便写报告/做对照
    csv_path = OUTPUT_DIR / "metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["类别", "Precision", "Recall", "F1"])
        for item in per_class:
            writer.writerow([item["class"], item["precision"], item["recall"], item["f1"]])
        writer.writerow(["整体 mAP@0.5", results["overall"]["mAP@0.5"], "", ""])
        writer.writerow(["整体 mAP@0.5:0.95", results["overall"]["mAP@0.5:0.95"], "", ""])
        writer.writerow(["FPS", results["overall"]["fps"], "", ""])

    print("\n===== 评估结果汇总 =====")
    print(json.dumps(results["overall"], ensure_ascii=False, indent=2))
    print(f"结果已保存：{json_path}")
    print(f"表格已保存：{csv_path}")


if __name__ == "__main__":
    main()
