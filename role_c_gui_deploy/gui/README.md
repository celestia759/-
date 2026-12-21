# 安全帽检测桌面端（角色 C：系统集成与 GUI）

## 一、系统简介
基于 YOLOv5s 目标检测模型与 PyQt5 桌面界面开发，识别图片中施工人员是否佩戴安全帽，
显示检测框、类别、置信度，并统计已佩戴 / 未佩戴人数。

## 二、目录结构
```
role_c_gui_deploy/
├── gui/
│   ├── main.py            # 界面主程序（PyQt5）
│   ├── detector.py        # 检测封装（torch.hub 本地加载 YOLOv5）
│   ├── README.md
│   └── models/
│       └── best.pt        # 模型权重（走网盘归档，不进 Git）
└── yolov5/
    └── yolov5-master/     # 第三方 YOLOv5 源码库（走网盘归档 / git clone，不进 Git）
```

> 注意：`yolov5` 目录与 `gui` 目录同级并排，**不要**放进 `gui` 里面。
> `detector.py` 按 `../yolov5/yolov5-master` 相对路径加载本地源码库。

## 三、运行环境
- 操作系统：Windows 10 / 11
- Python：3.8 及以上
- 依赖库：PyQt5、torch、opencv-python、pandas
  - 本端推理通过 `torch.hub` 本地加载 YOLOv5；`ultralytics` 是 YOLOv5 源码库的内部依赖，
    本端与角色 D 评估脚本共用同一套本地加载路线。

## 四、安装依赖
```
pip install pyqt5 opencv-python torch pandas -i https://mirrors.aliyun.com/pypi/simple/
```

## 五、部署与运行
1. 从网盘归档解压 `best.pt` 到 `gui/models/`，解压（或 `git clone https://github.com/ultralytics/yolov5`）
   `yolov5-master` 到上面的 `role_c_gui_deploy/yolov5/` 位置。
2. 命令行进入 `gui` 文件夹：
   ```
   cd role_c_gui_deploy/gui
   ```
3. 启动界面：
   ```
   python main.py
   ```
4. 窗口中点击「选择图片并检测」，选择图片即可查看检测结果与人数统计。

## 六、功能说明
- 识别图片中人员是否佩戴安全帽；
- 显示检测框、类别标签（`helmet` / `no-helmet`）及置信度；
- 统计已佩戴与未佩戴安全帽的人数。

## 七、常见问题
1. 提示缺少模块：重新执行「安装依赖」。
2. 提示找不到 `hubconf.py`：检查 `gui` 与 `yolov5` 是否同级，且
   `yolov5-master` 内包含 `hubconf.py`。
3. 首次运行较慢：模型加载属正常现象，等待即可。
