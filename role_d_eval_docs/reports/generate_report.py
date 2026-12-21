"""
角色 D：评估报告生成脚本
读取 metrics/results.json 与 bad_cases/bad_case_summary.json，
自动填充生成 reports/evaluation_report.md。

用法：
  python role_d_eval_docs/reports/generate_report.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRICS_JSON = ROOT / "role_d_eval_docs" / "metrics" / "results.json"
BADCASE_JSON = ROOT / "role_d_eval_docs" / "bad_cases" / "bad_case_summary.json"
REPORT_PATH = ROOT / "role_d_eval_docs" / "reports" / "evaluation_report.md"


def load_json(path: Path, default):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    metrics = load_json(METRICS_JSON, {})
    overall = metrics.get("overall", {})
    per_class = metrics.get("per_class", [])
    badcase = load_json(BADCASE_JSON, {})

    # 逐类别指标表格
    class_rows = "\n".join(
        f"| {c['class']} | {c['precision']} | {c['recall']} | {c['f1']} | {c.get('ap50', '-')} |"
        for c in per_class
    ) or "| - | - | - | - | - |"

    report = f"""# 安全帽检测 项目评估报告（角色 D）

## 一、项目概述
- 项目名称：安全帽检测（目标检测）
- 检测类别：{', '.join(metrics.get('classes', ['helmet', 'no-helmet']))}
- 模型权重：`{metrics.get('model_weight', '待角色B 提供')}`
- 数据集配置：`{metrics.get('dataset', '待角色A 提供')}`

## 二、测试方案
- 测试集由角色 A 划分，与训练集/验证集不重叠；
- 评估划分：test；置信度阈值 {overall.get('conf_threshold', metrics.get('conf_threshold', '-'))}，NMS IoU 阈值 {overall.get('nms_threshold', metrics.get('nms_threshold', '-'))}；
- 评估指标：mAP@0.5、mAP@0.5:0.95、Precision、Recall、F1-Score、FPS。

## 三、整体评估结果

| 指标 | 数值 |
| --- | --- |
| mAP@0.5 | {overall.get('mAP@0.5', '-')} |
| mAP@0.5:0.95 | {overall.get('mAP@0.5:0.95', '-')} |
| Precision | {overall.get('precision', '-')} |
| Recall | {overall.get('recall', '-')} |
| F1-Score | {overall.get('f1', '-')} |
| FPS | {overall.get('fps', '-')} |
| 单张推理耗时(ms) | {overall.get('inference_ms_per_image', '-')} |

## 四、逐类别结果

| 类别 | Precision | Recall | F1 | AP50 |
| --- | --- | --- | --- | --- |
{class_rows}

## 五、Bad Case 分析
- 测试图片数：{badcase.get('total_images', '-')}
- 误检(FP)：{badcase.get('fp', '-')}
- 漏检(FN)：{badcase.get('fn', '-')}
- Bad Case 共 {badcase.get('bad_case_count', '-')} 条；标注图见 `bad_cases/output/`，明细见 `bad_cases/bad_cases.csv`，逐条归因见 `bad_cases/attribution_template.md`。

### 典型 Bad Case 与归因
- `helmet.000063.jpg`：工地密集场景，远处、被钢筋/砖墙遮挡的工人头盔被漏检（绿色 FN 框），同时存在把人头误判为头盔（红色 FP 框）。归因：小目标、遮挡、场景密集；反馈 A/B。
- `helmet.000173.jpg`：背景人群中未戴头盔人员被漏检，伴随低置信度的 no-helmet 误报。归因：人头与头盔类别相似、no-helmet 样本不足；反馈 B/A。
- `helmet.000541.JPG`：会议室正装人员未戴头盔被漏检，女性人头被误判为头盔。归因：类别相似、室内场景样本少；反馈 B/A。
- 共性问题：no-helmet 测试样本偏少，类别不均衡，是该类召回偏低的主因；密集、遮挡、远距离场景的头盔漏检次之。

## 六、结论与改进建议

### 6.1 优点
- helmet 类检测效果较好：Precision、Recall、AP50 见第四节；整体 Precision 可控，误报总体不多。

### 6.2 不足
- no-helmet 召回明显偏低，漏检主要集中在背景人群、室内场景与小目标；
- 密集、遮挡、远距离场景下头盔漏检偏多；
- CPU 推理实时性有限，需要 GPU 或模型量化/导出 ONNX 提速。

### 6.3 改进建议（按角色）
- **反馈 A**：补充 no-helmet 样本（背景人群、室内正装场景），补充远距离、遮挡、小目标场景，复核难例标注。
- **反馈 B**：增加 no-helmet 与难例采样，均衡类别权重，复核置信度/NMS 阈值，必要时提高输入分辨率。
- **反馈 C**：界面推理阈值与离线评估保持一致，对齐预处理与坐标还原；后续可导出 ONNX / TensorRT 在 GPU 上提速。

### 6.4 复测安排
- 待 A/B 优化后，在同一 test 划分复测，对比 mAP@0.5、F1、no-helmet 召回的变化，并记入反馈闭环表。
"""

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"评估报告已生成：{REPORT_PATH}")


if __name__ == "__main__":
    main()
