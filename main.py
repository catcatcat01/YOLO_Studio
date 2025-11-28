import os
import shutil
import asyncio
import yaml
import cv2
from typing import List
from fastapi import FastAPI, UploadFile, File, Form, WebSocket, BackgroundTasks, Request, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO

app = FastAPI()

# 配置路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
DATASET_DIR = os.path.join(STATIC_DIR, "dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LABELS_DIR = os.path.join(DATASET_DIR, "labels")
RUNS_DIR = os.path.join(STATIC_DIR, "runs")
TEST_DIR = os.path.join(STATIC_DIR, "test")
PROJECTS_DIR = os.path.join(STATIC_DIR, "projects")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# 自动创建目录
for p in [IMAGES_DIR, LABELS_DIR, RUNS_DIR, TEST_DIR, PROJECTS_DIR, MODELS_DIR]:
    os.makedirs(p, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory="templates")

# 全局状态
training_status = {"is_training": False, "epoch": 0, "total_epochs": 0}
ws_manager = []

def project_paths(name: str):
    base = os.path.join(PROJECTS_DIR, name)
    ds = os.path.join(base, "dataset")
    imgs = os.path.join(ds, "images")
    lbls = os.path.join(ds, "labels")
    meta = os.path.join(base, "meta.json")
    os.makedirs(imgs, exist_ok=True)
    os.makedirs(lbls, exist_ok=True)
    return base, ds, imgs, lbls, meta

# --- WebSocket 管理 ---
async def broadcast_log(data: dict):
    for ws in ws_manager:
        try:
            await ws.send_json(data)
        except:
            pass

@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse("projects.html", {"request": request})

@app.get("/annotate")
async def page_annotate(request: Request):
    return templates.TemplateResponse("annotate.html", {"request": request})

@app.get("/train")
async def page_train(request: Request):
    return templates.TemplateResponse("train.html", {"request": request})

@app.get("/results")
async def page_results(request: Request):
    return templates.TemplateResponse("results.html", {"request": request})

@app.get("/test")
async def page_test(request: Request):
    return templates.TemplateResponse("test.html", {"request": request})

# --- 标注相关 API ---
@app.post("/api/upload")
async def upload_image(project: str = Form(...), file: UploadFile = File(...)):
    _, _, images_dir, _, _ = project_paths(project)
    file_path = os.path.join(images_dir, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return {"filename": file.filename, "url": f"/static/projects/{project}/dataset/images/{file.filename}"}

@app.post("/api/upload_images")
async def upload_images(project: str = Form(...), files: List[UploadFile] = File(...)):
    _, _, images_dir, _, _ = project_paths(project)
    saved = []
    for f in files:
        if not f.filename.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        path = os.path.join(images_dir, f.filename)
        with open(path, "wb") as buffer:
            shutil.copyfileobj(f.file, buffer)
        saved.append(f.filename)
    return {"count": len(saved)}

@app.post("/api/upload_zip")
async def upload_zip(project: str = Form(...), zip_file: UploadFile = File(...)):
    name = zip_file.filename
    if not name.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Only .zip supported")
    _, _, images_dir, _, _ = project_paths(project)
    tmp_zip = os.path.join(images_dir, name)
    with open(tmp_zip, "wb") as buffer:
        shutil.copyfileobj(zip_file.file, buffer)
    extract_dir = os.path.join(images_dir, os.path.splitext(name)[0])
    os.makedirs(extract_dir, exist_ok=True)
    import zipfile
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        for member in zf.namelist():
            if member.lower().endswith((".png", ".jpg", ".jpeg")):
                zf.extract(member, extract_dir)
    for root, _, files in os.walk(extract_dir):
        for f in files:
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                src = os.path.join(root, f)
                dst = os.path.join(images_dir, f)
                if os.path.abspath(src) != os.path.abspath(dst):
                    shutil.move(src, dst)
    os.remove(tmp_zip)
    shutil.rmtree(extract_dir, ignore_errors=True)
    return {"status": "success"}

@app.get("/api/images")
async def get_images(project: str):
    # 获取所有图片及其标注状态
    images = []
    _, _, images_dir, labels_dir, _ = project_paths(project)
    for f in os.listdir(images_dir):
        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
            txt_name = os.path.splitext(f)[0] + ".txt"
            has_label = os.path.exists(os.path.join(labels_dir, txt_name))
            images.append({"name": f, "url": f"/static/projects/{project}/dataset/images/{f}", "annotated": has_label})
    return images

@app.post("/api/delete_image")
async def delete_image(project: str = Form(...), image_name: str = Form(...)):
    _, _, images_dir, labels_dir, _ = project_paths(project)
    img_path = os.path.join(images_dir, image_name)
    txt_name = os.path.splitext(image_name)[0] + ".txt"
    lbl_path = os.path.join(labels_dir, txt_name)
    if os.path.exists(img_path):
        os.remove(img_path)
    if os.path.exists(lbl_path):
        os.remove(lbl_path)
    return {"status": "success"}

@app.post("/api/delete_images")
async def delete_images(project: str = Form(...), names: str = Form(...)):
    import json
    items = json.loads(names)
    count = 0
    for name in items:
        _, _, images_dir, labels_dir, _ = project_paths(project)
        img_path = os.path.join(images_dir, name)
        txt_name = os.path.splitext(name)[0] + ".txt"
        lbl_path = os.path.join(labels_dir, txt_name)
        if os.path.exists(img_path):
            os.remove(img_path)
            count += 1
        if os.path.exists(lbl_path):
            os.remove(lbl_path)
    return {"deleted": count}

@app.post("/api/save_annotation")
async def save_annotation(
    project: str = Form(...),
    image_name: str = Form(...),
    boxes: str = Form(...),
    classes: str = Form(...)
):
    """保存标注结果为 YOLO 格式 .txt"""
    import json
    box_list = json.loads(boxes) # [{x, y, w, h, class_id, class_name?}, ...]
    incoming_names = [s.strip() for s in classes.split(',') if s.strip()]
    
    # 读取图片获取尺寸
    _, ds_dir, images_dir, labels_dir, _ = project_paths(project)
    class_file = os.path.join(ds_dir, "classes.txt")
    if os.path.exists(class_file):
        with open(class_file, "r", encoding="utf-8") as f:
            existing_names = [s.strip() for s in f.read().strip().split(',') if s.strip()]
    else:
        existing_names = []
    idx_map = {}
    for i, name in enumerate(incoming_names):
        if name in existing_names:
            idx_map[i] = existing_names.index(name)
        else:
            existing_names.append(name)
            idx_map[i] = len(existing_names) - 1
    img_path = os.path.join(images_dir, image_name)
    img = cv2.imread(img_path)
    h_img, w_img = img.shape[:2]
    
    yolo_lines = []
    for box in box_list:
        # 坐标归一化 (xywh -> 0~1)
        # 前端传来的是中心点吗？这里假设前端传来的是左上角 x,y 和 w,h
        # YOLO 需要: class_id x_center y_center width height (全部归一化)
        
        x_center = (box['x'] + box['w'] / 2) / w_img
        y_center = (box['y'] + box['h'] / 2) / h_img
        w_norm = box['w'] / w_img
        h_norm = box['h'] / h_img
        cid_in = int(box.get('class_id', 0))
        cname = str(box.get('class_name', incoming_names[cid_in] if cid_in < len(incoming_names) else '')).strip()
        if cname:
            if cname in existing_names:
                cid = existing_names.index(cname)
            else:
                existing_names.append(cname)
                cid = len(existing_names) - 1
        else:
            cid = idx_map.get(cid_in, cid_in)
        
        yolo_lines.append(f"{cid} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")
        
    txt_name = os.path.splitext(image_name)[0] + ".txt"
    with open(os.path.join(labels_dir, txt_name), "w") as f:
        f.write("\n".join(yolo_lines))
        
    # 更新 classes.txt：只追加新类别，保持原索引不变
    with open(class_file, "w", encoding="utf-8") as f:
        f.write(','.join(existing_names))

    return {"status": "success"}

# --- 训练相关 API ---
def ensure_model_weights(model_name: str) -> str:
    if os.path.isabs(model_name) and os.path.exists(model_name):
        return model_name
    name = os.path.basename(model_name)
    local_path = os.path.join(MODELS_DIR, name)
    if os.path.exists(local_path):
        return local_path
    try:
        from ultralytics.utils.downloads import attempt_download_asset
        tmp = attempt_download_asset(name, repo="ultralytics/assets", release="latest")
        if tmp and os.path.exists(tmp):
            try:
                shutil.move(tmp, local_path)
            except Exception:
                try:
                    shutil.copy2(tmp, local_path)
                except Exception:
                    pass
            if os.path.exists(local_path):
                return local_path
    except Exception:
        pass
    return model_name

def run_yolo_process(epochs: int, batch: int, model_name: str, project_name: str):
    global training_status
    training_status["is_training"] = True
    training_status["total_epochs"] = epochs

    # 1. 动态生成 data.yaml
    _, ds_dir, _, _, _ = project_paths(project_name)
    class_file = os.path.join(ds_dir, "classes.txt")
    if os.path.exists(class_file):
        with open(class_file, 'r') as f:
            names = f.read().strip().split(',')
    else:
        names = ["object"] # 默认

    yaml_content = {
        'path': os.path.abspath(ds_dir),
        'train': 'images', # 简单起见，训练集验证集用同一个目录
        'val': 'images',
        'names': {i: name for i, name in enumerate(names)}
    }
    
    yaml_path = os.path.join(ds_dir, "data.yaml")
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f)

    # 2. 初始化模型
    resolved = ensure_model_weights(model_name)
    model = YOLO(resolved)

    # 3. 定义回调
    def on_train_epoch_end(trainer):
        metrics = getattr(trainer, "metrics", {}) or {}
        
        # 提取验证集指标
        def mget(*keys, default=0.0):
            for k in keys:
                v = metrics.get(k)
                if v is not None:
                    return v
            return default

        # 提取训练集 Loss
        # trainer.loss_items 通常是 Tensor [box, cls, dfl]
        loss_items = getattr(trainer, "loss_items", None)
        box_val, cls_val = 0.0, 0.0
        
        if loss_items is not None:
            # 如果是 Tensor，转为 list
            if hasattr(loss_items, "detach"):
                try:
                    loss_items = loss_items.detach().cpu().tolist()
                except Exception:
                    pass
            elif hasattr(loss_items, "cpu"):
                 try:
                    loss_items = loss_items.cpu().tolist()
                 except Exception:
                    pass
            
            # 尝试作为 list/tuple 读取
            if isinstance(loss_items, (list, tuple)) and len(loss_items) >= 2:
                box_val = loss_items[0]
                cls_val = loss_items[1]
        
        # 备用：从 keys 中尝试获取 (兼容旧版本)
        if box_val == 0.0:
            box_val = mget("train/box_loss", "train/box", "box_loss", "loss_box")
        if cls_val == 0.0:
            cls_val = mget("train/cls_loss", "train/cls", "cls_loss", "loss_cls")

        # 确保转为 float
        def to_float(x):
            try:
                return float(x)
            except Exception:
                try:
                    return float(getattr(x, "item")())
                except Exception:
                    return 0.0
        
        box_val = to_float(box_val)
        cls_val = to_float(cls_val)
        
        map50 = mget("metrics/mAP50(B)", "metrics/mAP50", "mAP50", "metrics/mAP50-95(B)", "metrics/mAP50-95", "mAP50-95")
        
        msg = {
            "type": "log",
            "epoch": trainer.epoch + 1,
            "total": trainer.epochs,
            "box_loss": round(box_val, 4),
            "cls_loss": round(cls_val, 4),
            "map50": round(float(map50), 4),
            "project": project_name
        }
        # 同步转异步 hack
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(broadcast_log(msg))
        loop.close()

    model.add_callback("on_fit_epoch_end", on_train_epoch_end)

    # 4. 开始训练

    results = model.train(
        data=yaml_path,
        epochs=epochs,
        batch=batch,
        imgsz=640,
        project=RUNS_DIR,
        name=project_name,
        exist_ok=True
    )
    
    training_status["is_training"] = False
    
    # 通知前端训练完成
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(broadcast_log({
        "type": "finished",
        "result_img": f"/static/runs/{project_name}/results.png",
        "project": project_name
    }))
    loop.close()

@app.post("/api/train")
async def start_training(
    epochs: int = Form(...),
    batch: int = Form(...),
    model: str = Form(...),
    project_name: str = Form(...),
    bg_tasks: BackgroundTasks = None
):
    if training_status["is_training"]:
        return {"status": "error", "msg": "Training already in progress"}
    
    bg_tasks.add_task(run_yolo_process, epochs, batch, model, project_name)
    return {"status": "started"}

@app.post("/api/projects/create")
async def create_project(project_name: str = Form(...), owner: str = Form(...), members: str = Form(""), desc: str = Form("")):
    name = project_name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="项目名称不能为空")
    base = os.path.join(PROJECTS_DIR, name)
    if os.path.exists(base):
        raise HTTPException(status_code=400, detail="项目已存在")
    _, _, _, _, meta = project_paths(name)
    import json, time
    data = {"name": name, "owner": owner, "members": [m.strip() for m in members.split(',') if m.strip()], "desc": desc, "created_at": int(time.time())}
    with open(meta, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return {"status": "success"}

@app.get("/api/projects")
async def list_projects():
    import json
    items = []
    for name in os.listdir(PROJECTS_DIR):
        base = os.path.join(PROJECTS_DIR, name)
        if not os.path.isdir(base):
            continue
        _, ds_dir, imgs, _, meta = project_paths(name)
        meta_data = {}
        if os.path.exists(meta):
            try:
                with open(meta, "r", encoding="utf-8") as f:
                    meta_data = json.load(f)
            except:
                meta_data = {"name": name}
        img_count = len([f for f in os.listdir(imgs) if f.lower().endswith((".png", ".jpg", ".jpeg"))])
        runs_path = os.path.join(RUNS_DIR, name)
        weights = os.path.join(runs_path, "weights", "best.pt")
        result_img = os.path.join(runs_path, "results.png")
        items.append({
            "name": name,
            "owner": meta_data.get("owner"),
            "members": meta_data.get("members", []),
            "desc": meta_data.get("desc", ""),
            "image_count": img_count,
            "has_weights": os.path.exists(weights),
            "result_img": f"/static/runs/{name}/results.png" if os.path.exists(result_img) else None
        })
    return items

@app.get("/api/download_model")
async def download_model(project: str):
    path = os.path.join(RUNS_DIR, project, "weights", "best.pt")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Model not found")
    return FileResponse(path, filename=f"{project}_best.pt", media_type="application/octet-stream")

@app.get("/api/classes")
async def get_classes(project: str):
    _, ds_dir, _, _, _ = project_paths(project)
    cf = os.path.join(ds_dir, "classes.txt")
    if os.path.exists(cf):
        with open(cf, "r", encoding="utf-8") as f:
            return {"classes": f.read().strip()}
    return {"classes": "person,car,dog"}

@app.get("/api/project_result")
async def project_result(project: str):
    result_img = os.path.join(RUNS_DIR, project, "results.png")
    return {"result_img": f"/static/runs/{project}/results.png" if os.path.exists(result_img) else None}

@app.post("/api/projects/delete")
async def delete_project(project_name: str = Form(...)):
    base, _, _, _, _ = project_paths(project_name)
    if os.path.exists(base):
        shutil.rmtree(base)
    run_dir = os.path.join(RUNS_DIR, project_name)
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    # 删除测试输出目录前缀匹配
    for name in os.listdir(TEST_DIR):
        if name.startswith(project_name + "_"):
            p = os.path.join(TEST_DIR, name)
            if os.path.isdir(p):
                shutil.rmtree(p)
    return {"status": "success"}

@app.post("/api/projects/delete_batch")
async def delete_projects(projects: str = Form(...)):
    import json
    try:
        names = json.loads(projects)
    except Exception:
        raise HTTPException(status_code=400, detail="参数格式错误")
    deleted = 0
    for project_name in names:
        base, _, _, _, _ = project_paths(project_name)
        if os.path.exists(base):
            shutil.rmtree(base)
        run_dir = os.path.join(RUNS_DIR, project_name)
        if os.path.exists(run_dir):
            shutil.rmtree(run_dir)
        for name in os.listdir(TEST_DIR):
            if name.startswith(project_name + "_"):
                p = os.path.join(TEST_DIR, name)
                if os.path.isdir(p):
                    shutil.rmtree(p)
        deleted += 1
    return {"status": "success", "deleted": deleted}

@app.post("/api/test_infer_project")
async def test_infer_project(project: str = Form(...), names: str = Form(...), weights_project: str = Form(None)):
    import json
    items = json.loads(names)
    wproj = weights_project or project
    weights = os.path.join(RUNS_DIR, wproj, "weights", "best.pt")
    if not os.path.exists(weights):
        raise HTTPException(status_code=404, detail="Weights not found")
    base, ds_dir, images_dir, labels_dir, _ = project_paths(project)
    sources = [os.path.join(images_dir, n) for n in items if os.path.exists(os.path.join(images_dir, n))]
    if not sources:
        raise HTTPException(status_code=400, detail="No valid project images")
    
    model = YOLO(weights)
    model_names = model.names
    
    # 获取项目定义的类别（如果存在）
    project_classes = []
    class_file = os.path.join(ds_dir, "classes.txt")
    has_project_classes = False
    if os.path.exists(class_file):
        with open(class_file, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content:
                project_classes = [x.strip() for x in content.split(',') if x.strip()]
                has_project_classes = True

    import time
    stamp = str(int(time.time()))
    out_name = f"{wproj}_on_{project}_{stamp}"
    # 使用较低阈值确保能检测到
    results = model.predict(source=sources, save=True, project=TEST_DIR, name=out_name, exist_ok=True, conf=0.01, iou=0.5)
    pred_dir = os.path.join(TEST_DIR, out_name)
    
    def iou_xyxy(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0
        
    details = []
    tp_sum = 0
    fp_sum = 0
    fn_sum = 0
    has_gt_any = False
    urls = []
    
    for r in results:
        img_name = os.path.basename(r.path)
        w = r.orig_shape[1]
        h = r.orig_shape[0]

        # 读取该图片的 GT
        gt = []
        txt = os.path.splitext(img_name)[0] + ".txt"
        lbl_path = os.path.join(labels_dir, txt)
        if os.path.exists(lbl_path):
            with open(lbl_path, "r") as f:
                for line in f.read().strip().splitlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cid = int(float(parts[0]))
                        xc = float(parts[1]) * w
                        yc = float(parts[2]) * h
                        ww = float(parts[3]) * w
                        hh = float(parts[4]) * h
                        x1 = xc - ww / 2
                        y1 = yc - hh / 2
                        x2 = xc + ww / 2
                        y2 = yc + hh / 2
                        gt.append({"xyxy": [x1, y1, x2, y2], "class_id": cid})

        # 提取预测结果
        preds = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy().tolist()
            cls = r.boxes.cls.cpu().numpy().tolist()
            conf = r.boxes.conf.cpu().numpy().tolist()
            for i in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[i]
                ci = int(cls[i]) if cls[i] is not None else 0
                cf = float(conf[i]) if conf[i] is not None else 0.0
                preds.append({
                    "xyxy": [float(x1), float(y1), float(x2), float(y2)],
                    "class_id": ci,
                    "conf": cf
                })

        # 过滤预测结果：如果项目定义了类别，只保留属于该类别的预测
        final_preds = []
        for p in preds:
            # 获取预测类别的名称
            p_name = model_names.get(p['class_id'])
            if p_name is None:
                p_name = str(p['class_id'])
            
            if has_project_classes:
                if p_name in project_classes:
                    final_preds.append(p)
            else:
                # 未标注数据集（或无classes.txt），显示所有训练使用的类别
                final_preds.append(p)
        preds = final_preds

        # 绘制预测框 + 置信度
        save_name = os.path.splitext(img_name)[0] + "_pred.jpg"
        save_path = os.path.join(pred_dir, save_name)
        img_draw = cv2.imread(r.path)
        
        if img_draw is not None:
            for p in preds:
                x1, y1, x2, y2 = p["xyxy"]
                cf = p["conf"]
                ci = p["class_id"]
                cname = model_names.get(ci, str(ci))
                
                # 绘制绿色框
                cv2.rectangle(img_draw, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                # 绘制标签背景和文字
                label = f"{cname} {cf:.2f}"
                t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(img_draw, (int(x1), int(y1) - t_size[1] - 5), (int(x1) + t_size[0], int(y1)), (0, 255, 0), -1)
                cv2.putText(img_draw, label, (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            cv2.imwrite(save_path, img_draw)
        else:
            # 如果读取失败，尝试使用 YOLO 自动保存的图（可能包含未过滤的框，但总比没有好）
            # 但由于我们要过滤，最好还是确保 img_draw 成功
            sp = os.path.join(pred_dir, img_name)
            if os.path.exists(sp):
                save_path = sp
        
        urls.append(f"/static/test/{out_name}/{os.path.basename(save_path)}?t={stamp}")

        # 指标计算（只在该图存在 GT 时计算）
        if len(gt) > 0:
            has_gt_any = True
            used = [False] * len(preds)
            matched = 0
            for g in gt:
                best_iou = 0.0
                best_j = -1
                for j, p in enumerate(preds):
                    if used[j]:
                        continue
                    # 严格匹配类别 ID？如果项目之间 ID 不一致，这里会失败。
                    # 假设 ID 一致，或者用户接受 ID 匹配。
                    # 如果要更智能，应该匹配 Name。
                    # 这里尝试匹配 Name
                    g_id = g["class_id"]
                    # GT 的 class_id 对应 project_classes 中的索引
                    # 我们需要获取 GT 的 Name
                    g_name = ""
                    if has_project_classes and g_id < len(project_classes):
                        g_name = project_classes[g_id]
                    
                    p_id = p["class_id"]
                    p_name = model_names.get(p_id, str(p_id))
                    
                    # 如果能获取到名字，优先按名字匹配
                    match_class = False
                    if g_name and p_name:
                        if g_name == p_name:
                            match_class = True
                    else:
                        # 降级到 ID 匹配
                        if p_id == g_id:
                            match_class = True
                            
                    if not match_class:
                        continue

                    i = iou_xyxy(p["xyxy"], g["xyxy"])
                    if i > best_iou:
                        best_iou = i
                        best_j = j
                
                if best_j >= 0 and best_iou >= 0.3:
                    used[best_j] = True
                    matched += 1
            
            tp = matched
            fp = len([u for u in used if not u])
            fn = max(0, len(gt) - matched)
            tp_sum += tp
            fp_sum += fp
            fn_sum += fn
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            details.append({
                "image": img_name,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "pred_count": len(preds),
                "gt_count": len(gt)
            })
        else:
            details.append({
                "image": img_name,
                "precision": None,
                "recall": None,
                "pred_count": len(preds),
                "gt_count": len(gt)
            })
            
    if has_gt_any:
        total_prec = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
        total_rec = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
        summary = {"precision": round(total_prec, 4), "recall": round(total_rec, 4), "tp": tp_sum, "fp": fp_sum, "fn": fn_sum, "has_gt": True}
    else:
        summary = {"precision": None, "recall": None, "tp": 0, "fp": 0, "fn": 0, "has_gt": False}
    return {"urls": urls, "details": details, "summary": summary}

@app.post("/api/test_infer")
async def test_infer(project: str = Form(...), files: List[UploadFile] = File(...), weights_project: str = Form(None)):
    wproj = weights_project or project
    weights = os.path.join(RUNS_DIR, wproj, "weights", "best.pt")
    if not os.path.exists(weights):
        raise HTTPException(status_code=404, detail="Weights not found")
    model = YOLO(weights)
    model_names = model.names
    
    import time
    stamp = str(int(time.time()))
    out_name = f"{wproj}_on_{project}_{stamp}"
    out_dir = os.path.join(TEST_DIR, out_name)
    os.makedirs(out_dir, exist_ok=True)
    local_paths = []
    for f in files:
        if not f.filename.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        p = os.path.join(out_dir, f.filename)
        with open(p, "wb") as buffer:
            shutil.copyfileobj(f.file, buffer)
        local_paths.append(p)
    if not local_paths:
        raise HTTPException(status_code=400, detail="No valid images")
    
    results = model.predict(source=local_paths, save=True, project=TEST_DIR, name=out_name, exist_ok=True, conf=0.01, iou=0.5)
    pred_dir = os.path.join(TEST_DIR, out_name)
    urls = []
    details = []
    pred_total_sum = 0
    
    for r in results:
        img_name = os.path.basename(r.path)
        save_name = os.path.splitext(img_name)[0] + "_pred.jpg"
        save_path = os.path.join(pred_dir, save_name)
        img_draw = cv2.imread(r.path)
        if img_draw is None:
            try:
                img_draw = r.plot()
            except Exception:
                img_draw = None
        preds = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy().tolist()
            cls = r.boxes.cls.cpu().numpy().tolist()
            conf = r.boxes.conf.cpu().numpy().tolist()
            for i in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[i]
                ci = int(cls[i]) if cls[i] is not None else 0
                cf = float(conf[i]) if conf[i] is not None else 0.0
                preds.append({
                    "xyxy": [float(x1), float(y1), float(x2), float(y2)],
                    "xywh": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "class_id": ci,
                    "conf": cf
                })
                if img_draw is not None:
                    cname = model_names.get(ci, str(ci))
                    # 绘制绿色框
                    cv2.rectangle(img_draw, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    label = f"{cname} {cf:.2f}"
                    t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    cv2.rectangle(img_draw, (int(x1), int(y1) - t_size[1] - 5), (int(x1) + t_size[0], int(y1)), (0, 255, 0), -1)
                    cv2.putText(img_draw, label, (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        if img_draw is not None:
            cv2.imwrite(save_path, img_draw)
        else:
            sp = os.path.join(pred_dir, img_name)
            if os.path.exists(sp):
                save_path = sp
        urls.append(f"/static/test/{out_name}/{os.path.basename(save_path)}?t={stamp}")
        pred_total_sum += len(preds)
        details.append({
            "image": os.path.basename(r.path),
            "precision": None,
            "recall": None,
            "pred_count": len(preds)
        })
    summary = {"has_gt": False, "pred_total": pred_total_sum, "images": len(local_paths)}
    return {"urls": urls, "details": details, "summary": summary}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    ws_manager.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except:
        ws_manager.remove(websocket)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
