# 小组测验项目（四人协作）

> 项目主题：（在此填写，如：基于深度学习的目标检测 / 图像分类 / OCR 识别系统）
> 成员：A 数据工程 ｜ B 算法训练 ｜ C 系统集成与 GUI ｜ D 测试评估与文档

## 一、目录结构与角色分配

| 目录 | 负责人 | 职责范围 |
| --- | --- | --- |
| `role_a_data_pipeline/` | 角色 A | 数据爬取、清洗、标注、数据增强、数据集划分 |
| `role_b_model_train/` | 角色 B | 网络结构搭建、模型训练、超参数调优、过拟合/欠拟合调整 |
| `role_c_gui_deploy/` | 角色 C | GUI 界面、模型格式转换、推理对接、多线程/视频流优化 |
| `role_d_eval_docs/` | 角色 D | 测试方案、测试集构建、指标评估、Bad Case 归因、报告与文档 |
| `shared/` | 全员共用 | 公共预处理、工具函数、全局配置（避免各人各写一套导致不一致） |
| `docs/` | 全员共用 | 分工明细、接口对齐规范、协作流程 |

## 二、推荐运行顺序（迭代推进，不必等前一人 100% 完成）

1. A 先产出第一版可用数据集 → B 跑通基线模型
2. C 先用随机权重/公开权重搭好界面与推理流程 → B 出稳定权重后再接替换
3. D 离线评估模型，系统集成后再做整机与视频流测试
4. D 汇总 Bad Case → 反馈给 A/B/C 迭代优化（形成闭环）

## 三、快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 数据准备（角色 A）
#    见 role_a_data_pipeline/README.md

# 3. 模型训练（角色 B）
#    见 role_b_model_train/README.md

# 4. 启动 GUI（角色 C）
#    见 role_c_gui_deploy/README.md

# 5. 评估测试（角色 D）
#    见 role_d_eval_docs/README.md
```

## 四、协作约定（务必先读 docs/COLLABORATION.md）

- 每人只在自己角色目录内写代码，公共改动先在群里对齐
- 大文件（数据集、模型权重、ONNX）**不要提交到 Git**，放网盘并在文档里记录链接与版本号
- 分支：`main` 为稳定版；个人开发分支 `feat-data` / `feat-train` / `feat-gui` / `feat-eval`
