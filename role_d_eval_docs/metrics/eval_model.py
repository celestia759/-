"""
角色 D：模型评估主脚本（YOLOv5 hub 本地推理）
评估指标：mAP@0.5、mAP@0.5:0.95、Precision、Recall、F1-Score、推理速度 FPS。

运行前准备：
  1. 已安装依赖：pip install -r requirements.txt
  2. 角色A 提供数据集 data.yaml（路径见 shared/config.yaml -> data.data_yaml），
     数据集解压到本机 datasets/helmet 目录；
  3. 角色B 提供训练权重（路径见 shared/config.yaml -> model.weight）；
  4. 角色C 的 yolov5-master 源码库位于 role_c_gui_deploy/yolov5/yolov5-master
     （网盘归档解压，或 git clone https://github.com/ultralytics/yolov5）。

说明：B 交付的是原生 YOLOv5 仓库训练的权重，本机通过 torch.hub 本地加载，
与角色 C 端推理路线一致，不使用 ultralytics 的 YOLO() 加载。

用法：
  python role_d_eval_docs/metrics/eval_model.py
"""
import json
import csv
import random
from pathlib import Path

import yaml
import cv2

from metrics_utils import (
    f1_score, measure_fps, iou, average_precision,
    load_yolov5_hub, parse_yolo5_df,
)

# 路径定位：本文件位于 role_d_eval_docs/metrics/，项目根目录在上两级
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "shared" / "config.yaml"
OUTPUT_DIR = ROOT / "role_d_eval_docs" / "metrics"
# 第三方 YOLOv5 源码库（与 C 端共用，网盘归档 / clone，不进 Git）
HUB_REPO = ROOT / "role_c_gui_deploy" / "yolov5" / "yolov5-master"

IOU_MATCH = 0.5      # 判定命中的 IoU 阈值（评估 operating point）
MAP95_THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_dir(data: dict, key: str, yaml_dir: Path) -> Path:
    """把 data.yaml 里的相对路径解析为绝对路径（path 以 yaml 所在目录为基准）。"""
    base = data.get("path", ".")
    rel = data.get(key)
    if rel is None:
        raise ValueError(f"data.yaml 缺少 {key} 划分配置。")
    p = Path(rel)
    return p if p.is_absolute() else yaml_dir / base / p


def image_to_label(img_path: Path) -> Path:
    """YOLO 目录映射：images/<split>/x.jpg -> labels/<split>/x.txt"""
    parts = list(img_path.parts)
    idx = parts.index("images")
    parts[idx] = "labels"
    parts[-1] = img_path.stem + ".txt"
    return Path(*parts)


def load_gt(label_path: Path, img_w: int, img_h: int, class_names):
    """读取 YOLO 标签，返回 [(cls_id, xyxy框), ...]。"""
    gts = []
    if not label_path.exists():
        return gts
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        x1 = (cx - w / 2) * img_w
        y1 = (cy - h / 2) * img_h
        x2 = (cx + w / 2) * img_w
        y2 = (cy + h / 2) * img_h
        gts.append((cls_id, [x1, y1, x2, y2]))
    return gts


def collect_detections(model, test_dir: Path):
    """在测试集上逐张推理，返回每张图的 GT 与预测框。"""
    images = list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png"))
    records = []
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        label_path = image_to_label(img_path)
        gts = load_gt(label_path, w, h, None)
        results = model(img)
        preds = parse_yolo5_df(results.pandas().xyxy[0])
        records.append({"image": img_path.name, "gts": gts, "preds": preds})
    return records


def match_at_iou(records, iou_th: float, num_classes: int):
    """按 IoU 阈值逐类一对一匹配，返回每类 tp/fp/fn 与匹配记录。"""
    tp = [0] * num_classes
    fp = [0] * num_classes
    fn = [0] * num_classes
    matches = [[] for _ in range(num_classes)]

    for rec in records:
        gts = rec["gts"]
        preds = rec["preds"]
        gt_matched = [False] * len(gts)
        pred_matched = [False] * len(preds)

        for pi, (p_cls, p_conf, p_box) in enumerate(preds):
            best_iou, best_gi = 0.0, -1
            for gi, (g_cls, g_box) in enumerate(gts):
                if gt_matched[gi] or g_cls != p_cls:
                    continue
                v = iou(p_box, g_box)
                if v > best_iou:
                    best_iou, best_gi = v, gi
            if best_gi >= 0 and best_iou >= iou_th:
                gt_matched[best_gi] = True
                pred_matched[pi] = True
                tp[p_cls] += 1
                matches[p_cls].append((p_conf, True))
            else:
                fp[p_cls] += 1
                matches[p_cls].append((p_conf, False))

        for gi, (g_cls, _) in enumerate(gts):
            if not gt_matched[gi]:
                fn[g_cls] += 1

    return tp, fp, fn, matches


def main():
    cfg = load_config()
    class_names = cfg["classes"]
    conf = cfg["inference"]["conf_threshold"]
    iou = cfg["inference"]["nms_threshold"]
    num_classes = len(class_names)

    data_yaml = ROOT / cfg["data"]["data_yaml"]
    weight_path = ROOT / cfg["model"]["weight"]

    if not weight_path.exists():
        raise FileNotFoundError(f"未找到模型权重：{weight_path}，请等待角色B 提供。")
    if not data_yaml.exists():
        raise FileNotFoundError(f"未找到数据集配置：{data_yaml}，请等待角色A 提供。")
    if not HUB_REPO.exists():
        raise FileNotFoundError(
            f"未找到 YOLOv5 源码库：{HUB_REPO}，请从网盘归档解压或 clone。")

    with open(data_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    test_dir = resolve_dir(data, "test", data_yaml.parent)
    if not test_dir.exists():
        raise FileNotFoundError(f"测试集目录不存在：{test_dir}")

    # 1. 加载 YOLOv5 hub 模型并在测试集上推理
    model = load_yolov5_hub(weight_path, HUB_REPO, conf=conf, iou=iou)
    records = collect_detections(model, test_dir)

    # 2. mAP@0.5 与整体 / 逐类 P、R、F1（operating point = IoU 0.5）
    tp, fp, fn, matches = match_at_iou(records, IOU_MATCH, num_classes)

    per_class = []
    aps50 = []
    for c, name in enumerate(class_names):
        precision = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) > 0 else 0.0
        recall = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) > 0 else 0.0
        f1 = f1_score(precision, recall)
        mg = sorted(matches[c], key=lambda x: -x[0])
        ap = average_precision(mg, tp[c] + fn[c])
        aps50.append(ap)
        per_class.append({
            "class": name,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "ap50": round(ap, 4),
        })

    map50 = sum(aps50) / num_classes if num_classes else 0.0

    # 3. mAP@0.5:0.95（在多个 IoU 阈值上重复匹配，再对类别与阈值取平均）
    aps95 = []
    for th in MAP95_THRESHOLDS:
        tp2, fp2, fn2, mt2 = match_at_iou(records, th, num_classes)
        for c in range(num_classes):
            mg = sorted(mt2[c], key=lambda x: -x[0])
            aps95.append(average_precision(mg, tp2[c] + fn2[c]))
    map95 = sum(aps95) / len(aps95) if aps95 else 0.0

    total_tp, total_fp, total_fn = sum(tp), sum(fp), sum(fn)
    overall_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    overall_f1 = f1_score(overall_p, overall_r)

    # 4. 推理速度 FPS（在测试集随机一张图上测速）
    images = list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png"))
    sample = cv2.imread(str(random.choice(images)))
    fps, avg_ms = measure_fps(model, sample)

    # 5. 汇总结果并落盘
    results = {
        "model_weight": str(weight_path),
        "dataset": str(data_yaml),
        "classes": class_names,
        "conf_threshold": conf,
        "nms_threshold": iou,
        "overall": {
            "mAP@0.5": round(map50, 4),
            "mAP@0.5:0.95": round(map95, 4),
            "precision": round(overall_p, 4),
            "recall": round(overall_r, 4),
            "f1": round(overall_f1, 4),
            "fps": fps,
            "inference_ms_per_image": avg_ms,
        },
        "per_class": per_class,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    csv_path = OUTPUT_DIR / "metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["类别", "Precision", "Recall", "F1", "AP50"])
        for item in per_class:
            writer.writerow([item["class"], item["precision"], item["recall"],
                             item["f1"], item["ap50"]])
        writer.writerow(["整体 mAP@0.5", results["overall"]["mAP@0.5"], "", "", ""])
        writer.writerow(["整体 mAP@0.5:0.95", results["overall"]["mAP@0.5:0.95"], "", "", ""])
        writer.writerow(["FPS", results["overall"]["fps"], "", "", ""])

    print("\n===== 评估结果汇总 =====")
    print(json.dumps(results["overall"], ensure_ascii=False, indent=2))
    print("逐类别：")
    for item in per_class:
        print(f"  {item['class']}: P={item['precision']} R={item['recall']} "
              f"F1={item['f1']} AP50={item['ap50']}")
    print(f"结果已保存：{json_path}")
    print(f"表格已保存：{csv_path}")


if __name__ == "__main__":
    main()
