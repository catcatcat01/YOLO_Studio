# 部署与运行指南

本文档介绍在 Windows 环境下运行与部署 YOLO Studio 的推荐做法，并给出可选的生产部署方案与常见问题处理。

## 环境准备
- 操作系统：Windows 10/11（Linux/macOS 亦可，命令略有差异）
- Python：建议 3.10 及以上
- 依赖：`FastAPI`、`Uvicorn`、`Ultralytics`、`OpenCV`、`PyYAML` 等，见 `requirements.txt`
- 可选 GPU：安装与显卡/驱动匹配的 PyTorch CUDA 版本后，`ultralytics` 会自动优先使用 GPU

## 安装依赖
1. 创建并激活虚拟环境：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```
2. 安装项目依赖：
   ```powershell
   pip install -r requirements.txt
   ```
3. 验证 GPU 可用性（可选）：
   ```powershell
   python -c "import torch; print(torch.cuda.is_available())"
   ```

## 开发模式运行
- 带热重载启动：
  ```powershell
  uvicorn main:app --reload --host 0.0.0.0 --port 8000
  ```
- 访问页面：`http://localhost:8000/`
- 典型流程：创建项目 → 上传图片 → 标注 → 训练 → 结果/推理

## 生产部署（轻量方案）
- 使用 `uvicorn` 前台启动：
  ```powershell
  uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
  ```
- 推荐反向代理（示例 Nginx 配置片段）：
  ```nginx
  server {
      listen 80;
      server_name your.domain;
      location / {
          proxy_pass http://127.0.0.1:8000;
          proxy_set_header Host $host;
          proxy_set_header X-Real-IP $remote_addr;
          proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
      }
  }
  ```
- Windows 注册为服务（可选，使用 NSSM）：
  ```powershell
  nssm install YOLOStudio "C:\Path\to\python.exe" "C:\Path\to\YOLO_Studio\-m" uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
  nssm start YOLOStudio
  ```

## 数据目录与权限
- 关键目录：
  - `static/projects/` 项目数据（`images/`、`labels/`、`classes.txt`、`data.yaml`）
  - `static/runs/` 训练结果与权重（`weights/best.pt` 等）
  - `static/test/` 推理输出
  - `models/` 模型权重缓存与自定义权重
- 运行账户需具备对以上目录的读写权限；部署前可预先创建并授权

## 模型权重管理
- 训练时可直接输入如 `yolov8n.pt`、`yolo11n.pt`，系统会尝试下载并缓存到 `models/`
- 也可使用绝对路径权重（例如 `D:\weights\custom.pt`）
- 相关逻辑见 `main.py:231`（自动解析/下载缓存）

## 备份与迁移
- 备份以下目录即可完整迁移：
  - `static/projects/`、`static/runs/`、`static/test/`、`models/`
- 迁移到新机器后仍需安装依赖并启动服务

## 常见问题
- 端口占用：更换端口，例如 `uvicorn main:app --port 8001`
- OpenCV 或 PyTorch 安装失败：使用国内镜像源安装或升级 `pip`，并确保 Python 版本符合要求
- 权重未找到：确认 `static/runs/<project>/weights/best.pt` 是否存在，或推理时选择正确的 `weights_project`
- 训练指标未刷新：检查浏览器控制台与服务端日志，WebSocket 在 `main.py:801`

## 可选：Docker 化部署（示例）
> 以下示例仅供参考，项目无需 Node/前端构建，直接运行后端服务即可。
```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
```

部署完成后，访问 `http://<服务器IP或域名>:80/`（或 `:8000/`，取决于反向代理设置）即可使用平台。
