# 协作流程与 Git 约定

## 一、仓库与分支

- 主分支：`main`（始终保持可运行的稳定版本）
- 个人开发分支：

| 角色 | 分支名 |
| --- | --- |
| A 数据工程 | `feat-data` |
| B 算法训练 | `feat-train` |
| C 集成 GUI | `feat-gui` |
| D 测试文档 | `feat-eval` |

## 二、标准提交流程

```bash
# 1. 开发前先拉取最新 main
git checkout main
git pull origin main

# 2. 切到自己的分支（首次：git checkout -b feat-data）
git checkout feat-data

# 3. 写完代码后提交
git add .
git commit -m "A: 完成数据清洗与标签格式统一"
git push -u origin feat-data

# 4. 在 GitHub 网页上新建 Pull Request，目标合并到 main
#    互相简单核对后再合并；合并后其他人重新 git pull
```

## 三、提交信息规范

格式：`角色: 做了什么`，例如：
- `A: 补充训练集划分脚本与增强策略配置`
- `B: 新增 lr=1e-3 的对照实验记录`
- `C: 接入 ONNX 推理，修复视频流卡顿`
- `D: 输出 mAP/F1/FPS 评估报告与 Bad Case 清单`

## 四、文件归属边界（避免冲突）

- 只修改自己角色目录内的文件
- `shared/`、`requirements.txt`、根目录 `README.md` 的改动，先在群里说明并确认
- 不要改别人目录下已有的脚本，确需修改先沟通

## 五、大文件与版本管理

- 数据集、模型权重（`.pth/.pt/.onnx/.weights`）一律不提交 Git
- 统一放网盘，在 `docs/` 对应文档里记录：文件名、版本号、网盘链接、产出人、日期
- 权重版本要写清：例如 `best_v2_2026-12-19.onnx`，避免 C/D 拿错版本

## 六、进度同步

- 每天/隔天在群里同步：已产出什么、接口有无变动、卡点是什么
- 接口（输入尺寸、标签格式、输出字段）一旦变更，必须通知相关角色并更新 `docs/interface_spec.md`
