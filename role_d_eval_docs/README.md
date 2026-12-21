# 角色 D：测试评估与文档统筹（安全帽检测 / YOLOv5s）

> 负责人：刘静怡　分支：`feat-eval`
> 上游：角色 A 的测试集、角色 B 的模型权重、角色 C 的集成系统
> 下游：评估结论与 Bad Case 反馈给 A/B/C 迭代优化

## 一、我的板块与脚本

| 子目录 | 文件 | 作用 |
| --- | --- | --- |
| `test_sets/` | `build_test_set.py` | 校验测试集完整性、统计各类别样本数、检查 train/val/test 是否泄漏 |
| `metrics/` | `eval_model.py` | 通过 torch.hub 本地加载 YOLOv5s 权重，在 test 划分上评估 mAP/P/R/F1，并测 FPS，结果存 `results.json`、`metrics.csv` |
| `metrics/` | `metrics_utils.py` | IoU、F1、FPS 测量、AP 计算等辅助函数 |
| `bad_cases/` | `collect_bad_cases.py` | 逐框比对预测与 GT，收集误检(FP)/漏检(FN)，保存标注图并导出归因工作表 |
| `bad_cases/` | `attribution_template.md` | Bad Case 归因分类参考与反馈闭环记录表 |
| `reports/` | `generate_report.py` | 读取评估结果与 Bad Case 汇总，自动生成 `evaluation_report.md` |

## 二、运行顺序

```bash
# 0. 安装依赖
pip install -r requirements.txt

# 1. 校验测试集（依赖角色A 的 data.yaml）
python role_d_eval_docs/test_sets/build_test_set.py

# 2. 模型评估（依赖角色B 的权重 + 角色A 的测试集）
python role_d_eval_docs/metrics/eval_model.py

# 3. 收集并归因 Bad Case
python role_d_eval_docs/bad_cases/collect_bad_cases.py

# 4. 生成评估报告
python role_d_eval_docs/reports/generate_report.py
```

## 三、对接依赖（代码中已用 TODO 标注）

- **对接角色 A**：数据集 `data.yaml` 路径、类别名与顺序，见 `shared/config.yaml -> data`；测试集划分是否无泄漏由 `build_test_set.py` 校验。
- **对接角色 B**：模型权重 `.pt` 路径，见 `shared/config.yaml -> model.weight`；评估指标与 B 训练时的阈值、类别顺序保持一致。
- **第三方源码库**：评估与 Bad Case 脚本通过 torch.hub 本地加载 YOLOv5，源码库须位于
  `role_c_gui_deploy/yolov5/yolov5-master/`（网盘归档解压，或 `git clone https://github.com/ultralytics/yolov5`）。
- **对接角色 C**：系统集成后的整机/视频流测试，在 C 交付后补充；若界面结果与离线评估不一致，排查预处理/阈值/坐标还原（反馈 C）。

## 四、本次评估结果速览（test 划分，CPU 推理）

### 4.1 测试集校验

| 划分 | 图片数 | 标注框数 | helmet | no-helmet |
| --- | --- | --- | --- | --- |
| train | 535 | 1704 | 1543 | 161 |
| val | 65 | 212 | 194 | 18 |
| test | 65 | 203 | 183 | 20 |

- train / val / test 之间**无文件名重复**，未发现数据泄漏；
- 类别分布不均衡：`no-helmet` 样本明显偏少，是该类召回偏弱的主要原因之一。

### 4.2 整体评估指标

| 指标 | 数值 | 说明 |
| --- | --- | --- |
| mAP@0.5 | 0.5754 | IoU=0.5 下的平均精度均值 |
| mAP@0.5:0.95 | 0.3838 | 多 IoU 阈值（0.50–0.95）下的平均精度均值 |
| Precision | 0.8482 | 预测框中真正为正样本的比例 |
| Recall | 0.7980 | 真实框中被成功检出的比例 |
| F1-Score | 0.8223 | 精确率/召回率调和平均 |
| FPS | 6.12 | CPU 单张平均约 163.29 ms（仅作本机参考，GPU 上会显著提高） |

### 4.3 逐类别结果

| 类别 | Precision | Recall | F1 | AP50 |
| --- | --- | --- | --- | --- |
| helmet | 0.8556 | 0.8415 | 0.8485 | 0.7732 |
| no-helmet | 0.7273 | 0.4000 | 0.5161 | 0.3775 |

### 4.4 Bad Case 统计

- 测试图片 65 张，共 **70 条** Bad Case，涉及 **24 张**图片；
- 漏检 FN：helmet 29 条、no-helmet 12 条（合计 41）；
- 误检 FP：helmet 26 条、no-helmet 3 条（合计 29）；
- 明细见 `bad_cases/bad_cases.csv`，逐条归因见 `bad_cases/attribution_template.md`。

## 五、Bad Case 归因与反馈闭环

| 错误类型 | 样本现象 | 主要归因 | 反馈对象 | 优化建议 |
| --- | --- | --- | --- | --- |
| FN 头盔漏检 | 工地/人群中远处、被钢筋或砖墙遮挡的工人未被检出 | 小目标、遮挡、场景密集 | A / B | 补充远距离与遮挡样本，提高输入分辨率，增加随机遮挡增强 |
| FN 未戴头盔漏检 | 背景人群、室内正装人员未戴头盔被漏检 | 人头与头盔类别相似、no-helmet 样本不足 | B / A | 补充 no-helmet 难例，均衡两类采样，必要时调整损失权重 |
| FP 头盔误检 | 把人头、背景物体误判为头盔 | 类别相似、边界接近 | B | 增加难例样本，复核置信度/NMS 阈值 |
| FP 未戴头盔误检 | 低置信度背景误报为 no-helmet | 样本偏少、阈值偏松 | B | 适当提高置信度阈值，补充负样本 |

- 归因后区分：数据/标注问题反馈 A，模型问题反馈 B，前后处理/部署问题反馈 C；
- 本轮为**基线（第 1 轮）**，待 A/B/C 优化后复测，记录指标前后对比，形成 测试 → 反馈 → 优化 → 复测 的闭环。

## 六、答辩需要写清的点

1. **测试方案与测试集构建**：测试集由 A 按 seed=42 随机划分，覆盖戴头盔/未戴头盔两类，包含工地密集人群、背景人群、室内会议等场景；与训练/验证集严格不重叠，样本量与各类别分布见 `test_sets/test_set_stats.json`。
2. **评估指标口径**：置信度阈值 0.25，NMS IoU 阈值 0.45；评估指标与脚本见 `metrics/`，整体与逐类别结果见 4.2、4.3。
3. **Bad Case 归因与反馈闭环**：按 4.4 与第五节的分类定位问题，分别反馈 A/B/C；每一轮复测都要记录 mAP / P / R / F1 前后对比。

## 七、统筹事项

- 汇总四人分工与实验记录，统一整理最终文档；
- 核对 `docs/interface_spec.md` 中的版本、类别与指标是否与实际一致。
