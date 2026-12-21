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
        f"| {c['class']} | {c['precision']} | {c['recall']} | {c['f1']} |"
        for c in per_class
    ) or "| - | - | - | - |"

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

| 类别 | Precision | Recall | F1 |
| --- | --- | --- | --- |
{class_rows}

## 五、Bad Case 分析
- 测试图片数：{badcase.get('total_images', '-')}
- 误检(FP)：{badcase.get('fp', '-')}
- 漏检(FN)：{badcase.get('fn', '-')}
- Bad Case 明细与归因见 `bad_cases/bad_cases.csv` 与 `bad_cases/attribution_template.md`。

### 典型 Bad Case 与归因
<!-- 待 D 补充：挑选代表性误检/漏检图片，说明归因分类与反馈对象 -->

## 六、结论与改进建议
<!-- 待 D 补充：根据指标与 Bad Case 总结优缺点，列出反馈给 A/B/C 的优化项 -->
"""

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"评估报告已生成：{REPORT_PATH}")


if __name__ == "__main__":
    main()
