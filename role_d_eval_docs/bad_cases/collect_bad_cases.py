"""
角色 D：Bad Case 收集脚本
在测试集上跑推理，与真实标注(GT)逐框匹配，找出：
  - FN（漏检）：GT 存在但未被预测命中
  - FP（误检）：预测出的框没有对应 GT
并把叠加标注的图片保存到 bad_cases/output/，同时导出归因工作表 bad_cases.csv。

后续 D 需在 CSV 里补充归因分类，并反馈给对应角色优化（见 attribution_template.md）。

用法：
  python role_d_eval_docs/bad_cases/collect_bad_cases.py
"""
import csv
import json
from pathlib import Path

import yaml
import cv2

from ultralytics import YOLO
from metrics_utils import iou

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "shared" / "config.yaml"
OUTPUT_DIR = ROOT / "role_d_eval_docs" / "bad_cases" / "output"

IOU_MATCH = 0.5   # 判定命中的 IoU 阈值，评估与这里保持一致


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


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


def main():
    cfg = load_config()
    class_names = cfg["classes"]
    conf = cfg["inference"]["conf_threshold"]
    iou_th = cfg["inference"]["nms_threshold"]

    data_yaml = ROOT / cfg["data"]["data_yaml"]
    weight_path = ROOT / cfg["model"]["weight"]
    if not weight_path.exists():
        raise FileNotFoundError(f"未找到模型权重：{weight_path}，请等待角色B 提供。")
    if not data_yaml.exists():
        raise FileNotFoundError(f"未找到数据集配置：{data_yaml}，请等待角色A 提供。")

    with open(data_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    test_dir = Path(data["test"])
    if not test_dir.is_absolute():
        test_dir = ROOT / data.get("path", ".") / test_dir

    images = list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png"))
    model = YOLO(str(weight_path))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    fp_total = fn_total = 0

    for img_path in images:
        # 推理
        result = model.predict(str(img_path), conf=conf, iou=iou_th, verbose=False)[0]
        pred_boxes = []
        for box in result.boxes:
            cls_id = int(box.cls.item())
            conf_score = float(box.conf.item())
            xyxy = box.xyxy[0].tolist()
            pred_boxes.append([cls_id, conf_score, xyxy])

        # GT
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        label_path = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
        gts = load_gt(label_path, w, h, class_names)

        # 逐类匹配
        gt_matched = [False] * len(gts)
        pred_matched = [False] * len(pred_boxes)

        for pi, (p_cls, p_conf, p_box) in enumerate(pred_boxes):
            best_iou, best_gi = 0.0, -1
            for gi, (g_cls, g_box) in enumerate(gts):
                if gt_matched[gi] or g_cls != p_cls:
                    continue
                v = iou(p_box, g_box)
                if v > best_iou:
                    best_iou, best_gi = v, gi
            if best_gi >= 0 and best_iou >= IOU_MATCH:
                gt_matched[best_gi] = True
                pred_matched[pi] = True

        # 记录 FN（漏检）
        for gi, (g_cls, g_box) in enumerate(gts):
            if not gt_matched[gi]:
                fn_total += 1
                rows.append({
                    "image": img_path.name, "type": "FN(漏检)",
                    "gt_class": class_names[g_cls], "pred_class": "-",
                    "conf": "-", "iou": "-",
                    # 待 D 填写：归因分类 / 反馈对象 / 优化建议
                    "归因分类": "", "反馈对象": "", "优化建议": "",
                })
                cv2.rectangle(img, tuple(map(int, g_box[:2])), tuple(map(int, g_box[2:])), (0, 255, 0), 2)

        # 记录 FP（误检）
        for pi, (p_cls, p_conf, p_box) in enumerate(pred_boxes):
            if not pred_matched[pi]:
                fp_total += 1
                rows.append({
                    "image": img_path.name, "type": "FP(误检)",
                    "gt_class": "-", "pred_class": class_names[p_cls],
                    "conf": round(p_conf, 3), "iou": "-",
                    "归因分类": "", "反馈对象": "", "优化建议": "",
                })
                cv2.rectangle(img, tuple(map(int, p_box[:2])), tuple(map(int, p_box[2:])), (0, 0, 255), 2)

        # 仅保存存在 Bad Case 的图片
        if not (fn_total == 0 and fp_total == 0) and (not all(gt_matched) or not all(pred_matched)):
            cv2.imwrite(str(OUTPUT_DIR / img_path.name), img)

    # 导出 CSV 归因工作表
    csv_path = ROOT / "role_d_eval_docs" / "bad_cases" / "bad_cases.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "type", "gt_class", "pred_class",
                                               "conf", "iou", "归因分类", "反馈对象", "优化建议"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {"total_images": len(images), "fp": fp_total, "fn": fn_total, "bad_case_count": len(rows)}
    with open(OUTPUT_DIR.parent / "bad_case_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("===== Bad Case 收集完成 =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"标注图片目录：{OUTPUT_DIR}")
    print(f"归因工作表：{csv_path}")


if __name__ == "__main__":
    main()
