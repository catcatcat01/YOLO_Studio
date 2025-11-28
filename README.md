# YOLO Studio

一个集项目管理、数据标注、模型训练与推理于一体的轻量级 YOLO 全流程平台。后端基于 FastAPI，前端使用 Jinja2 + Vue 3（CDN）与 Tailwind（CDN），模型训练与推理由 Ultralytics YOLO 驱动。

## 功能概览
- 项目管理：创建、查看、删除项目，按项目隔离数据与结果
- 数据标注：上传图片，生成 YOLO 格式标签（`*.txt`）并维护 `classes.txt`
- 模型训练：选择模型权重（如 `yolov8n.pt`、`yolo11n.pt`），设置 `epochs` 与 `batch`，实时训练日志与指标图
- 结果浏览：训练曲线、混淆矩阵、最佳权重 `best.pt` 等自动输出到 `static/runs/<project>/`
- 项目内推理：使用最佳权重对项目图片进行批量预测，输出到 `static/test/<weights_project>_on_<project>_<timestamp>/`

## 技术栈
- 后端：`FastAPI`、`Uvicorn`
- 前端：`Jinja2 Templates`、`Vue 3`（CDN）、`Tailwind CSS`（CDN）
- 计算与工具：`Ultralytics YOLO`、`OpenCV`、`PyYAML`
- 运行环境：Windows（可选 GPU 加速，取决于 PyTorch/Ultralytics 的安装）

## 目录结构
```
YOLO_Studio/
├─ main.py                # 应用入口与路由
├─ requirements.txt       # 依赖列表
├─ models/                # 模型权重缓存（如 yolo11n.pt、yolov8n.pt）
├─ templates/             # 页面模板（projects/annotate/train/results/test）
└─ static/
   ├─ projects/<name>/dataset/{images,labels,classes.txt,data.yaml}
   ├─ runs/<project>/weights/{best.pt,last.pt}及训练可视化图
   └─ test/<weights_on_project_timestamp>/ 预测输出
```

## 快速开始
1. 创建并激活虚拟环境（Windows）：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```
2. 安装依赖：
   ```powershell
   pip install -r requirements.txt
   ```
3. 启动服务（二选一）：
   - 直接运行：
     ```powershell
     python main.py
     ```
   - 使用开发热重载：
     ```powershell
     uvicorn main:app --reload --host 0.0.0.0 --port 8000
     ```
4. 打开浏览器访问 `http://localhost:8000/`

## 核心模块与代码定位
- 应用入口与启动：`main.py:814`
- 图像上传接口：`main.py:83`
- 标签保存与类别维护：`main.py:165`
- 训练流程（生成 `data.yaml`、启动 YOLO、回调上报）：`main.py:255`
- 模型权重解析与自动下载缓存：`main.py:231`
- WebSocket 训练日志广播：`main.py:801`

## 数据与输出
- 每个项目在 `static/projects/<name>/dataset/` 下维护：
  - `images/` 原始图片
  - `labels/` YOLO 标签（`class x_center y_center width height`，归一化坐标）
  - `classes.txt` 项目类别列表（逗号分隔）
  - `data.yaml` 训练数据配置，训练时自动生成/更新
- 训练产物位于 `static/runs/<project>/`：
  - `weights/best.pt`、`weights/last.pt`
  - `results.png`、`confusion_matrix.png`、曲线与批次可视化
- 项目内推理输出位于 `static/test/<weights_on_project_timestamp>/`

## 模型权重使用说明
- 推荐将权重文件放在 `models/` 下；页面训练时传入如 `yolov8n.pt`、`yolo11n.pt` 等名称即可
- 若本地不存在，系统会尝试从 `ultralytics/assets` 下载并缓存至 `models/`（见 `main.py:231`）
- 也可传入绝对路径（如 `D:\path\to\custom.pt`），将直接使用该权重

## 常见问题
- GPU 加速：请先安装与显卡匹配的 PyTorch CUDA 版本，再安装 `ultralytics`；运行 `python -c "import torch; print(torch.cuda.is_available())"` 检查
- 端口占用：通过 `uvicorn main:app --port 8001` 更换端口
- 数据备份：备份 `static/projects`、`models`、`static/runs` 即可迁移核心数据与权重

---
如需部署与更多运行细节，请查看 `DEPLOYMENT.md`。
