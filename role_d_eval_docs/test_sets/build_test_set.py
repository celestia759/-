"""
角色 D：测试集构建与校验脚本
作用：
  1. 校验角色A 提供的测试集是否完整（每张图片都有对应标签文件）；
  2. 统计测试集图片数、标注框数、各类别样本数量；
  3. 检查 train/val/test 之间是否存在文件名重复（数据泄漏）。

用法：
  python role_d_eval_docs/test_sets/build_test_set.py
"""
from pathlib import Path
from collections import Counter

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "shared" / "config.yaml"


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_dir(data: dict, key: str, yaml_dir: Path) -> Path:
    """把 data.yaml 里的相对路径解析为绝对路径。

    data.yaml 的 path 以该 yaml 所在目录为基准（与 YOLO 约定一致），
    不能按项目根目录拼接，否则相对路径会逃出仓库根。
    """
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


def collect_images(img_dir: Path):
    return list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))


def main():
    cfg = load_config()
    class_names = cfg["classes"]

    data_yaml = ROOT / cfg["data"]["data_yaml"]
    if not data_yaml.exists():
        raise FileNotFoundError(f"未找到数据集配置：{data_yaml}，请等待角色A 提供。")

    with open(data_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    split_dirs = {k: resolve_dir(data, k, data_yaml.parent) for k in ("train", "val", "test")}
    stats = {"splits": {}, "leakage": [], "issues": []}

    # 记录各划分文件名，用于泄漏检查
    name_sets = {}
    for split, img_dir in split_dirs.items():
        if not img_dir.exists():
            stats["issues"].append(f"{split} 目录不存在：{img_dir}")
            name_sets[split] = set()
            continue

        images = collect_images(img_dir)
        name_sets[split] = {p.stem for p in images}

        missing_label = []
        class_counter = Counter()
        total_boxes = 0
        for img in images:
            label = image_to_label(img)
            if not label.exists():
                missing_label.append(img.name)
                continue
            for line in label.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                class_counter[class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"] += 1
                total_boxes += 1

        if missing_label:
            stats["issues"].append(f"{split} 有 {len(missing_label)} 张图片缺少标签，例：{missing_label[:5]}")

        stats["splits"][split] = {
            "images": len(images),
            "boxes": total_boxes,
            "per_class": dict(class_counter),
        }

    # 泄漏检查：同一文件名出现在多个划分
    all_names = {}
    for split, names in name_sets.items():
        for n in names:
            all_names.setdefault(n, []).append(split)
    leakage = {n: s for n, s in all_names.items() if len(s) > 1}
    stats["leakage"] = [{"image": n, "splits": s} for n, s in leakage.items()]

    # 输出统计结果
    out_path = ROOT / "role_d_eval_docs" / "test_sets" / "test_set_stats.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import json
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("===== 测试集校验结果 =====")
    for split, info in stats["splits"].items():
        print(f"[{split}] 图片 {info['images']} 张，标注框 {info['boxes']} 个，各类别：{info['per_class']}")
    if stats["issues"]:
        print("问题：")
        for issue in stats["issues"]:
            print("  - " + issue)
    if leakage:
        print(f"警告：发现 {len(leakage)} 个文件名跨划分重复（可能数据泄漏）。")
    else:
        print("train/val/test 无文件名重复。")
    print(f"统计结果已保存：{out_path}")


if __name__ == "__main__":
    main()
