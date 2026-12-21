# 安全帽检测项目 — D 角色交接说明（面向 A / B / C）

> 组别：第 19 组　｜　角色 D：测试评估与文档统筹　｜　负责人：刘静怡（学号 3252503230）
> 本文用于把 D 已完成的评估结果、数据/模型对接约定、复现方法、已知问题与反馈方式交接给 A（数据工程）、B（算法训练）、C（系统集成与 GUI）。

## 一、交接概览

| 角色 | 负责环节 | 目录 | 本次状态 |
| --- | --- | --- | --- |
| A 数据工程 | 采集 / 清洗 / 标注 / 增强 / 划分 | `role_a_data_pipeline/` | 数据集已归位并通过一致性核验 |
| B 算法训练 | 网络搭建 / 训练 / 超参调优 | `role_b_model_train/` | 权重 `best.pt` 已归位，D 已完成离线评估 |
| C 系统集成 | GUI / 推理封装 / 部署对接 | `role_c_gui_deploy/` | 界面与推理封装已归位，可本机启动 |
| D 测试评估 | 测试方案 / 指标评估 / Bad Case 归因 / 报告 | `role_d_eval_docs/` | 本轮基线评估、Bad Case 收集、报告均已完成 |

## 二、D 交付物清单

### 2.1 脚本（进 Git）

| 脚本 | 作用 | 输入 | 产出 |
| --- | --- | --- | --- |
| `test_sets/build_test_set.py` | 校验测试集完整性、统计各类别样本数、检查 train/val/test 是否泄漏 | `data.yaml` + 数据集 | `test_sets/test_set_stats.json` |
| `metrics/eval_model.py` | torch.hub 本地加载 YOLOv5s，在 test 划分上评估 mAP/P/R/F1 并测 FPS | 权重 + 数据集 + 源码库 | `metrics/results.json`、`metrics/metrics.csv` |
| `bad_cases/collect_bad_cases.py` | 逐框比对预测与 GT，收集 FP/FN，保存标注图并导出归因表 | 权重 + 数据集 + 源码库 | `bad_cases/bad_cases.csv`、`bad_case_summary.json`、`output/` 标注图 |
| `reports/generate_report.py` | 读取评估与 Bad Case 汇总，生成评估报告 | `results.json`、`bad_case_summary.json` | `reports/evaluation_report.md` |
| `metrics/metrics_utils.py` | IoU、F1、FPS、AP、hub 加载等辅助函数 | — | — |

### 2.2 评估产物（不进 Git，本地/网盘归档）

| 产物 | 路径 | 说明 |
| --- | --- | --- |
| 测试集统计 | `role_d_eval_docs/test_sets/test_set_stats.json` | 各划分图片数、框数、类别分布、泄漏检查 |
| 评估指标 | `role_d_eval_docs/metrics/results.json` | 整体与逐类指标、阈值、FPS |
| 指标表格 | `role_d_eval_docs/metrics/metrics.csv` | 逐类 P/R/F1/AP50 + 整体 mAP/FPS |
| Bad Case 明细 | `role_d_eval_docs/bad_cases/bad_cases.csv` | 70 条 FP/FN 记录（图片、类型、类别、置信度、归因列） |
| Bad Case 汇总 | `role_d_eval_docs/bad_cases/bad_case_summary.json` | 图片数、FP、FN、Bad Case 总数 |
| 标注图 | `role_d_eval_docs/bad_cases/output/` | 24 张叠加 FN(绿)/FP(红) 框的图片 |
| 评估报告 | `role_d_eval_docs/reports/evaluation_report.md` | 指标、典型归因、结论与改进建议 |

### 2.3 文档（进 Git）

- `role_d_eval_docs/README.md`：D 板块说明、运行顺序、指标速览、归因闭环表。
- `role_d_eval_docs/bad_cases/attribution_template.md`：归因分类参考、逐条归因记录、反馈闭环表。
- 本文件 `role_d_eval_docs/HANDOVER.md`：面向 A/B/C 的交接说明。

## 三、环境与依赖

- 解释器：Python 3.8.5；本机为 CPU 环境（torch 2.0.0+cpu、torchvision 0.15.1+cpu）。
- 主要依赖：numpy 1.23.5、pandas 2.0.3、opencv-python 5.0.0、PyYAML、scikit-learn、tqdm、PyQt5；完整清单见根目录 `requirements.txt`，安装：`pip install -r requirements.txt`。
- **模型加载注意（重要）**：B 交付的是**原生 YOLOv5 仓库训练的权重**，本机通过 `torch.hub` 本地加载源码库；**不要**用 ultralytics 包的 `YOLO("best.pt")` 加载，会报 “NOT forwards compatible with YOLOv8” 类错误。ultralytics 仅作为 YOLOv5 源码库内部依赖存在。

## 四、数据集交接（与 A 对齐）

### 4.1 数据集位置与划分

- 仓库内解压目录：`datasets/helmet/`（数据集本体不进 Git，走网盘归档）。
- 划分比例 8:1:1，seed=42，按类别分层；测试集只由 D 保管，训练过程不得参与。

| 划分 | 图片数 | 标注框数 | helmet | no-helmet |
| --- | --- | --- | --- | --- |
| train | 535 | 1704 | 1543 | 161 |
| val | 65 | 212 | 194 | 18 |
| test | 65 | 203 | 183 | 20 |

### 4.2 标注与类别约定

- 标签格式：YOLO txt（`类别 cx cy w h`，坐标归一化）。
- 类别顺序（必须与标签、推理、界面展示一致）：`0=helmet`（戴头盔），`1=no-helmet`（未戴头盔）。
- 全局类别名、输入尺寸、归一化方式、阈值统一在 `shared/config.yaml` 维护。

### 4.3 一致性核验结论（D 已完成）

将仓库数据集与 A 源目录 `D:\机器学习\program\yolo_dataset` 逐文件比对：

| 目录 | 源文件数 | 仓库文件数 | 缺失 | MD5 不一致 |
| --- | --- | --- | --- | --- |
| `images/` | 665 | 665 | 0 | 0 |
| `labels/` | 665 | 665 | 0 | 0 |
| `annotations_json/` | 665 | 665 | 0 | 0 |
| `splits/` | 3 | 3 | 0 | 0 |
| `verify_preview/` | 8 | 8 | 0 | 0 |

- `splits/train.txt`、`val.txt`、`test.txt`、`stats.json`、两份清单 xlsx、`classes.txt` 与源文件 MD5 一致；
- `data.yaml` 仅 `path` 一行使用仓库相对占位（未写他人机器绝对路径），类别名、类别顺序、train/val/test 划分与源文件一致；
- 结论：**仓库测试数据集与 A 提供的原始数据集完全一致，无缺失、无篡改。**

## 五、模型与推理对接（与 B / C 对齐）

- 权重：`role_b_model_train/checkpoints/best.pt`（C 端副本 `role_c_gui_deploy/gui/models/best.pt`，两份权重一致）。
- 源码库：`role_c_gui_deploy/yolov5/yolov5-master/`（torch.hub 本地加载，`trust_repo=True`）。
- 推理设置：输入 640×640；置信度阈值 `conf=0.25`；NMS IoU 阈值 `iou=0.45`（评估与界面保持一致）。
- 推理输出（YOLOv5 hub DataFrame）列：`xmin, ymin, xmax, ymax, confidence, class, name`。
- 对接约定见 `docs/interface_spec.md`：预处理 → 推理 → 后处理（坐标还原/阈值/NMS）→ 展示，前后处理口径必须与 B 训练时一致。

## 六、本轮基线评估结果（test 划分，CPU）

### 6.1 整体指标

| 指标 | 数值 |
| --- | --- |
| mAP@0.5 | 0.5754 |
| mAP@0.5:0.95 | 0.3838 |
| Precision | 0.8482 |
| Recall | 0.7980 |
| F1-Score | 0.8223 |
| FPS | 6.12（单张约 163.29 ms，CPU 参考值，GPU 上会显著提高） |

### 6.2 逐类别结果

| 类别 | Precision | Recall | F1 | AP50 |
| --- | --- | --- | --- | --- |
| helmet | 0.8556 | 0.8415 | 0.8485 | 0.7732 |
| no-helmet | 0.7273 | 0.4000 | 0.5161 | 0.3775 |

### 6.3 Bad Case 汇总

- 测试图片 65 张；误检 FP 29（helmet 26、no-helmet 3）；漏检 FN 41（helmet 29、no-helmet 12）；合计 **70 条**，涉及 **24 张**图片。
- 典型归因与逐条记录见 `bad_cases/attribution_template.md`，完整 70 条见 `bad_cases/bad_cases.csv`。

## 七、复现步骤

前置资产（均不进 Git，需先就位）：数据集 `datasets/helmet/`、权重 `best.pt`、YOLOv5 源码库 `role_c_gui_deploy/yolov5/yolov5-master/`。

```bash
# 0. 安装依赖
pip install -r requirements.txt

# 1. 校验测试集
python role_d_eval_docs/test_sets/build_test_set.py

# 2. 模型评估
python role_d_eval_docs/metrics/eval_model.py

# 3. 收集并归因 Bad Case
python role_d_eval_docs/bad_cases/collect_bad_cases.py

# 4. 生成评估报告
python role_d_eval_docs/reports/generate_report.py
```

> 报告中的典型归因与结论已固化进 `generate_report.py` 模板；重跑评估后指标表格自动刷新，归因/结论章节不会丢失。

## 八、已知问题与后续待办

1. **no-helmet 召回偏低（0.40）**：该类测试样本仅 20 框，类别不均衡；漏检集中在背景人群、室内正装场景与小目标。
2. **密集 / 遮挡 / 远距离场景**头盔漏检偏多，部分人头被误判为头盔（类别相似）。
3. **CPU 实时性有限**：约 6.12 FPS，后续需 GPU 推理，或导出 ONNX / TensorRT 提速。
4. **Bad Case 闭环待复测**：本轮为基线第 1 轮，A/B 尚未优化；待补样本、补难例、调阈值后，在同一 test 划分复测并回填指标对比。
5. 报告中“典型 Bad Case 归因”“结论与改进建议”已按本轮结果填写；后续如有新一轮优化，需同步更新归因表与闭环记录。

## 九、反馈闭环与分工

| 问题类型 | 反馈对象 | 典型方向 |
| --- | --- | --- |
| 数据/标注问题（漏标、错标、样本不均衡、场景缺失） | A | 补充样本、复核标注、过采样/数据增强 |
| 模型问题（难例漏检、类别混淆、阈值/损失） | B | 补难例、均衡类别权重、复核 conf/NMS 阈值、必要时提高输入分辨率 |
| 前后处理 / 部署 / 界面问题（训练正常但界面结果异常） | C | 对齐预处理与坐标还原、复核界面阈值、模型转换与提速 |

闭环流程：**评估 → 归因 → 反馈 A/B/C → 优化 → 同一 test 划分复测 → 记录 mAP / F1 / 召回前后对比**。

## 十、成员与角色（第 19 组）

| 学号 | 姓名 | 角色 |
| --- | --- | --- |
| 3252503230 | 刘静怡 | D 测试评估与文档统筹 |
| 3252503142 | 叶志勤 | 待组内确认（A/B/C 之一） |
| 3252503235 | 林静娴 | 待组内确认（A/B/C 之一） |
| 3252503124 | 黄永琦 | 待组内确认（A/B/C 之一） |

> 对接入口：全局类别、阈值、路径统一以 `shared/config.yaml` 为准；接口格式约定见 `docs/interface_spec.md`；分工明细见 `docs/division_of_labor.md`。
