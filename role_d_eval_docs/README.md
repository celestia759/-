# 角色 D：测试评估与文档统筹（安全帽检测 / YOLOv5s）

> 负责人：刘静怡　分支：`feat-eval`
> 上游：角色 A 的测试集、角色 B 的模型权重、角色 C 的集成系统
> 下游：评估结论与 Bad Case 反馈给 A/B/C 迭代优化

## 一、我的板块与脚本

| 子目录 | 文件 | 作用 |
| --- | --- | --- |
| `test_sets/` | `build_test_set.py` | 校验测试集完整性、统计各类别样本数、检查 train/val/test 是否泄漏 |
| `metrics/` | `eval_model.py` | 通过 torch.hub 本地加载 YOLOv5s 权重，在 test 划分上评估 mAP/P/R/F1，并测 FPS，结果存 `results.json`、`metrics.csv` |
| `metrics/` | `metrics_utils.py` | IoU、F1、FPS 测量等辅助函数 |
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

## 四、答辩需要写清的点

1. **测试方案与测试集构建**：
   - 测试集如何选取，覆盖戴头盔/未戴头盔两类，以及不同光照、遮挡、模糊、距离等场景；
   - 与训练/验证集严格不重叠，样本量与各类别分布在 `test_sets/test_set_stats.json` 中说明。
2. **评估指标**（口径与脚本见 `metrics/`）：

| 指标 | 含义 | 数值 |
| --- | --- | --- |
| mAP@0.5 | IoU=0.5 下的平均精度均值 |  |
| mAP@0.5:0.95 | 多 IoU 阈值下的平均精度均值 |  |
| Precision | 精确率 |  |
| Recall | 召回率 |  |
| F1-Score | 精确率/召回率调和平均 |  |
| FPS | 推理速度（帧/秒） |  |

3. **Bad Case 归因与反馈闭环**：

| 错误类型 | 样本现象 | 归因（光照/遮挡/模糊/类别相似/标注问题…） | 反馈对象 | 优化建议 |
| --- | --- | --- | --- | --- |
|  |  |  | A/B/C |  |

- 归因后区分：数据/标注问题反馈 A，模型问题反馈 B，前后处理/部署问题反馈 C；
- 记录优化前后指标对比，形成 测试 → 反馈 → 优化 → 复测 的闭环。

## 五、统筹事项

- 汇总四人分工与实验记录，统一整理最终文档；
- 核对 `docs/interface_spec.md` 中的版本、类别与指标是否与实际一致。
