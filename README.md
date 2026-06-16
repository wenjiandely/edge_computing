# Cloud-Edge PPE Safety Inspection Terminal

基于置信度分流的云边协同 PPE 安全巡检终端。项目面向树莓派 4B + 笔记本/工作站的局域网部署场景，完成边端快速检测、云端复核、PPE 风险判定、动态 UI 展示与困难样本回灌。

## Features

- 边端 YOLO 检测 + 云端高精度复核
- PPE 规则层：`person / helmet / safety-vest / head / tools`
- 风险优先 offload、周期抽检、模糊帧 offload、拥挤场景 offload
- OpenCV 全屏 UI，显示 `EDGE / CLOUD / DEGRADED`、延迟、offload ratio、风险状态
- 困难样本自动落盘，便于后续伪标注和快速微调
- 配置驱动，切换场景只改 `profiles/*.yaml`

## Project Layout

- `edge/edge_app.py`: 树莓派端主程序
- `cloud/server.py`: FastAPI 云端推理服务
- `common/`: 配置、共享 schema、PPE 规则、路由、检测运行时
- `models/export_edge.py`: 导出边端 NCNN 模型
- `train/finetune_sh17.py`: 基于 SH17 的微调脚本
- `profiles/`: PPE 与通用配置
- `tests/`: 核心逻辑单测

## Recommended Setup

1. 创建虚拟环境并安装依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. 准备权重

- 边端：将 SH17 的 `YOLOv8n` 权重放到 `weights/sh17/yolov8n.pt`
- 云端：将 SH17 的 `YOLOv8x` 权重放到 `weights/sh17/yolov8x.pt`

3. 导出边端 NCNN

```bash
python3 models/export_edge.py --weights weights/sh17/yolov8n.pt --imgsz 416 --output-dir weights/sh17/edge_ncnn
```

4. 启动云端服务

```bash
python3 cloud/server.py --profile profiles/ppe.yaml
```

5. 启动树莓派边端

```bash
python3 edge/edge_app.py --profile profiles/ppe.yaml
```

## Network

建议网线直连：

- 笔记本：`192.168.10.1`
- 树莓派：`192.168.10.2`

将 `profiles/ppe.yaml` 中 `network.cloud_base_url` 改为实际地址。

## Demo Tips

- 演示对象优先选择：安全帽、反光背心、工具、多人进出、遮挡和运动模糊
- 键盘控制：
  - `q` / `ESC`: 退出
  - `[` / `]`: 调整边端置信度阈值
  - `s`: 手动保存当前困难帧
- 建议准备三段对比演示：`edge-only`、`cloud-only`、`hybrid`

## Notes

- 默认相机输入使用 OpenCV；树莓派上若安装 `Picamera2`，可将 `runtime.camera_source` 设为 `picamera2`
- 若云端不可达，系统会自动退化为边端推理，并在界面上标记 `DEGRADED`

