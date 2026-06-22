# 基于置信度分流的云边协同 PPE 安全巡检终端实验报告分章节初稿

## 选题确定

### 问题背景

在制造业、装配车间、建筑施工入口和设备维护区域中，人员是否规范佩戴个人防护装备（Personal Protective Equipment, PPE）直接关系到人身安全与生产合规。传统人工巡检存在三个明显问题。第一，人工巡检具有间歇性，只能在有限时间窗内覆盖现场，难以实现持续监测。第二，人工判断容易受到疲劳、遮挡、光照变化和场景复杂度影响，存在漏检与误检。第三，若完全依赖中心服务器或远程云端进行视觉分析，则实时性、高带宽占用和网络稳定性会成为实际部署中的主要瓶颈。

因此，本项目不采用“单机跑一个模型”的简单方案，而是围绕边缘智能系统的真实工程矛盾展开设计：边缘设备算力有限，但又需要低时延；云端模型能力强，但通信与带宽成本更高。针对这一矛盾，我们提出一种基于置信度分流的云边协同视觉分析终端，在树莓派上完成快速初筛，在局域网服务器上完成困难样本复核，以实现性能、精度和工程可部署性的平衡。

从学术与工程结合的角度看，本课题同时覆盖了以下关键能力：

- 边缘 AI 模型部署与轻量化
- 目标检测与 PPE 合规分析
- 云边协同推理与动态路由
- 实时通信系统设计
- 嵌入式交互界面与外设联动

因此，该选题既符合“边缘终端开发板进行智能图像处理与应用”的课程要求，也具备较好的应用价值、展示效果与技术深度。

### 目标效果

本系统的目标是构建一个可在树莓派 4B 上稳定运行、并与笔记本 GPU 服务器协同工作的 PPE 安全巡检终端。系统以摄像头采集的实时视频流为输入，重点识别以下感兴趣目标：

- `person`
- `helmet`
- `safety-vest`
- `head`
- `tools`

系统的核心目标效果如下：

1. 树莓派端能够对视频帧进行实时检测，并在画面上显示检测框、类别、置信度与风险状态。
2. 当边端模型对关键目标判断不够确定，或出现遮挡、模糊、小目标、拥挤场景、疑似违规等困难样本时，系统能够自动将当前帧通过有线局域网发送至云端服务器进行高精度复核。
3. 云端复核结果能够回传至树莓派，更新最终显示结果，并在界面中明确标记当前帧属于 `EDGE`、`CLOUD` 或 `DEGRADED` 模式。
4. 系统能够对“未戴安全帽”“未穿反光背心”等状态进行连续帧分析，避免单帧抖动引起误报，并可联动 LED 或蜂鸣器进行提示。
5. 系统采用配置驱动设计，能够通过更改配置文件切换到其他检测场景，体现通用性与可复用性。

从演示效果上，本项目希望达成“既能看到框，又能看到调度”的展示目标。观众不仅能看到 PPE 检测结果，还能直观看到系统何时选择本地推理、何时触发云端复核、何时发生降级运行，从而体现边缘智能系统而非单纯目标检测程序的完整性。

## 系统架构

本系统采用“边缘采集与初筛 + 局域网云端复核 + 本地展示与告警”的三层协同架构。边缘节点使用树莓派 4B 与摄像头，负责采集图像、执行轻量化检测模型、分析置信度并做推理路由决策。云端节点使用搭载 RTX 4060 的笔记本作为局域网服务器，运行高精度 YOLO 模型，对困难样本进行二次分析。显示与交互层部署在树莓派本地 HDMI 屏幕，负责叠加检测框、风险信息、延迟和 offload ratio 等运行状态。

系统总体逻辑可表示为：

```mermaid
flowchart LR
    A["Raspberry Pi 4B<br/>Camera Input"] --> B["Edge Preprocess<br/>Resize / Blur Score / JPEG Encode"]
    B --> C["Edge Detector<br/>YOLOv8n + NCNN"]
    C --> D["PPE Rule Engine<br/>person-head-helmet-vest association"]
    D --> E{"Routing Decision<br/>Confidence / Blur / Risk / Periodic Sample"}
    E -->|Edge Accept| F["Local Result Fusion"]
    E -->|Cloud Review| G["HTTP Upload over Ethernet<br/>FastAPI / multipart-form"]
    G --> H["Laptop GPU Server<br/>YOLOv8x FP16"]
    H --> I["Cloud PPE Review"]
    I --> J["JSON Result Return"]
    J --> F
    F --> K["OpenCV HDMI UI<br/>Boxes / Mode / RTT / Offload Ratio"]
    F --> L["GPIO Alert<br/>LED / Buzzer"]
    F --> M["Hard Sample Cache<br/>for pseudo-label and fine-tuning"]
```

为突出边缘系统的工程合理性，本架构并未直接采用“所有帧均上传云端”的模式，而是采用条件性卸载。记第 \(t\) 帧图像为 \(I_t\)，边端模型输出检测集合为

\[
\mathcal{D}_t = \{(b_i, c_i, p_i)\}_{i=1}^{N_t}
\]

其中 \(b_i\) 表示边界框，\(c_i\) 表示类别，\(p_i\) 表示置信度。系统根据关键目标置信度、模糊度分数、目标尺度、场景拥挤度以及 PPE 风险状态构造路由判据函数

\[
R_t = f(\mathcal{D}_t, s_t^{blur}, s_t^{risk}, s_t^{size}, s_t^{crowd})
\]

若 \(R_t = 0\)，则当前帧直接在边端完成输出；若 \(R_t = 1\)，则该帧被卸载到云端服务器复核。

工程上，系统可拆分为以下功能模块：

- 图像采集模块：负责从 USB 摄像头或 Picamera2 获取实时帧。
- 边端检测模块：基于轻量化 YOLOv8n 模型进行快速检测。
- PPE 分析模块：将 `person` 与 `helmet/head/safety-vest` 建立空间关联，形成风险判断。
- 路由决策模块：基于边端检测结果决定是否 offload。
- 云端推理模块：接收上传 JPEG 帧，执行高精度 YOLOv8x 复核并返回 JSON。
- 可视化与告警模块：本地叠加检测结果并输出状态指示。
- 困难样本回灌模块：保存需要复核的样本，用于后续快速微调。

对应的项目代码结构如下：

- `edge/edge_app.py`：边端主程序
- `cloud/server.py`：云端 FastAPI 服务
- `common/ppe.py`：PPE 规则分析与简易追踪
- `common/routing.py`：云边分流决策
- `common/runtime.py`：统一检测运行时
- `profiles/ppe.yaml`：PPE 场景配置文件

## 技术细节

### 模型

#### 1. 模型选择依据

本项目的检测任务不是简单的图像分类，而是需要在实时视频中同时完成“目标定位 + 类别识别 + 规则关联”。因此模型应优先选择目标检测框架而不是分类网络。若采用 `MobileNetV3 + ResNet/VGG` 方案，虽然能够完成图像级分类，但无法自然提供人物、头部、安全帽、背心等 ROI 级信息，也难以构造“某个人是否佩戴了某件 PPE”的空间关系。因此，本项目最终采用基于 YOLO 的单阶段目标检测框架。

边端与云端模型分别选择：

- 边端：`YOLOv8n`
- 云端：`YOLOv8x`

这种组合的原因是：

1. `YOLOv8n` 参数量小、推理速度快，适合树莓派 4B 的 CPU 侧实时运行。
2. `YOLOv8x` 精度更高、特征表达更强，适合在 RTX 4060 上承担困难样本复核任务。
3. 边云均采用 YOLOv8 系列，可共享训练方式、标注格式、推理接口和部署脚本，能显著缩短开发周期。
4. SH17 数据集论文和开源仓库已提供基于 YOLOv8/YOLOv9/YOLOv10 的基准结果与预训练权重，复用价值高。

#### 2. YOLOv8 架构说明

根据参考论文 *What is YOLOv8: An In-Depth Exploration of the Internal Features of the Next-Generation Object Detector*，YOLOv8 的核心结构由 Backbone、Neck 和 Head 三部分组成：

- Backbone：负责从输入图像提取多尺度特征。
- Neck：融合不同尺度的特征图，增强对大小目标的共同检测能力。
- Head：输出边界框、类别和置信度预测。

YOLOv8 延续了 CSP 思想和多尺度特征融合策略，同时采用 anchor-free 检测头，使其在训练与推理上更简洁。其处理过程可形式化表示为

\[
F = \mathcal{B}(I), \qquad
\hat{F} = \mathcal{N}(F), \qquad
\hat{Y} = \mathcal{H}(\hat{F})
\]

其中 \(I\) 为输入图像，\(\mathcal{B}\) 表示 Backbone，\(\mathcal{N}\) 表示 Neck，\(\mathcal{H}\) 表示 Detection Head，\(\hat{Y}\) 为输出检测结果。

YOLOv8 的几个关键特性如下：

- Anchor-free 预测：不再依赖预定义 anchor box，减少超参数设计复杂度。
- CSP 特征提取：降低冗余计算并提升梯度流效率。
- FPN + PAN 颈部结构：加强高层语义与低层空间特征融合。
- 支持 mixed precision：云端训练和推理可使用 FP16 以提高速度。
- 统一 Python API：便于训练、验证、导出和部署。

#### 3. YOLOv8 的损失函数说明

YOLOv8 的训练目标通常由分类损失、定位损失与分布回归损失共同组成，可抽象写为

\[
\mathcal{L} = \lambda_{cls}\mathcal{L}_{cls} + \lambda_{box}\mathcal{L}_{box} + \lambda_{dfl}\mathcal{L}_{dfl}
\]

其中：

- \(\mathcal{L}_{cls}\) 为分类损失，衡量类别预测误差；
- \(\mathcal{L}_{box}\) 为边界框回归损失，通常与 IoU/CIoU 类指标相关；
- \(\mathcal{L}_{dfl}\) 为 Distribution Focal Loss，用于提高边界框回归精度。

以 IoU 为例，预测框 \(B_p\) 与真实框 \(B_g\) 的交并比定义为

\[
\text{IoU}(B_p, B_g) = \frac{|B_p \cap B_g|}{|B_p \cup B_g|}
\]

IoU 越大，说明模型定位越准确。在检测任务中，mAP、Precision、Recall 等指标均建立在 IoU 匹配基础上。

#### 4. 本项目中的模型分工

对于第 \(t\) 帧，边端模型输出关键目标最高置信度

\[
p_t^{max} = \max_{i \in \mathcal{K}} p_i
\]

其中 \(\mathcal{K}\) 表示属于关键类别集合 `person/helmet/safety-vest` 的检测实例。若

\[
p_t^{max} > \tau
\]

且画面清晰、未触发风险规则，则系统直接采用边端结果；否则触发云端复核。其中 \(\tau\) 是动态可调阈值，默认设为 0.55。

也就是说，本项目不是简单把两个模型串联，而是让小模型承担高频、低成本的常规判断，让大模型只处理边端不确定样本，从而实现

\[
\text{总时延} \approx (1-\rho)T_e + \rho(T_e + T_{net} + T_c)
\]

其中 \(\rho\) 表示 offload ratio，\(T_e\) 为边端推理时间，\(T_{net}\) 为通信往返时延，\(T_c\) 为云端推理时间。通过降低 \(\rho\)，可以在尽量不牺牲精度的前提下控制总体时延。

### 算法

#### 1. PPE 关联分析算法

目标检测只给出离散框，不能直接回答“某个人是否规范佩戴 PPE”。因此本项目在检测结果之上设计了规则层。设某个 `person` 检测框为

\[
B_p = (x_1, y_1, x_2, y_2)
\]

根据人体比例将其划分为上半身区域和躯干区域：

\[
B_{upper} = (x_1, y_1, x_2, y_1 + 0.45h)
\]

\[
B_{torso} = (x_1 + 0.1w, y_1 + 0.28h, x_2 - 0.1w, y_1 + 0.82h)
\]

其中 \(w = x_2 - x_1\)，\(h = y_2 - y_1\)。若 `helmet` 或 `head` 的中心点落入 \(B_{upper}\)，并与人物框具有一定空间重叠，则认为该目标与该人员关联。若 `safety-vest` 的中心点落入 \(B_{torso}\)，则认为背心与该人员关联。

在实现上，本项目采用以下规则：

- `head` 存在但 `helmet` 不存在：视为疑似未戴安全帽。
- `safety-vest` 不存在：视为疑似未穿反光背心。
- 同一人员连续 \(K\) 帧缺失目标才报警，本项目中 \(K=5\)。

设第 \(t\) 帧某个追踪对象的安全帽缺失状态为 \(m_t^{helmet}\in\{0,1\}\)，则连续缺失计数满足

\[
M_t^{helmet} =
\begin{cases}
0, & m_t^{helmet}=0 \\
M_{t-1}^{helmet}+1, & m_t^{helmet}=1
\end{cases}
\]

当 \(M_t^{helmet}\ge K\) 时，输出高风险告警。反光背心同理。该策略可以有效抑制单帧误检和检测抖动。

#### 2. 人员追踪与 ID 维持

为了实现连续帧规则判定，系统采用基于 IoU 的轻量级简易追踪方法。对当前帧的人体框集合 \(\{B_t^i\}\) 和上一帧已知轨迹框集合 \(\{B_{t-1}^j\}\)，计算两两 IoU：

\[
\text{IoU}(B_t^i, B_{t-1}^j)
\]

若最大 IoU 大于预设阈值 \(\gamma\)，则认为该检测继承上一帧的 track ID；否则分配新 ID。本项目中该方案优点是实现简单、无须额外深度特征提取，适合树莓派侧部署。虽然其稳健性不如 ByteTrack 或 BoT-SORT，但对于本项目的中低密度巡检场景已经足够。

#### 3. 云边分流算法

本项目的创新重点之一在于推理路由策略。系统不是仅依据单个分类置信度，而是综合多个条件判断是否 offload。定义决策函数

\[
R_t = \mathbb{I}
\left[
\left(p_t^{max} \le \tau\right)
\lor
\left(s_t^{blur} < \beta\right)
\lor
\left(s_t^{size} < \alpha\right)
\lor
\left(s_t^{risk} = 1\right)
\lor
\left(s_t^{crowd} = 1\right)
\lor
\left(t \bmod N = 0\right)
\right]
\]

其中：

- \(\tau\)：边端关键目标置信度阈值
- \(\beta\)：模糊度阈值
- \(\alpha\)：小目标面积占比阈值
- \(s_t^{risk}\)：是否疑似 PPE 违规
- \(s_t^{crowd}\)：是否存在多人重叠拥挤
- \(N\)：周期性抽检间隔

当 \(R_t = 1\) 时，该帧发送至云端。此策略的优点是：

- 将云端资源优先分配给真正困难的样本；
- 在局域网带宽受限时仍能保持系统稳定；
- 可以直接在界面上展示系统的智能调度过程；
- 保留后续自适应阈值优化和在线学习扩展空间。

#### 4. 模糊度计算

系统采用拉普拉斯算子方差作为图像清晰度估计指标。设灰度图像为 \(G\)，则模糊分数定义为

\[
s_t^{blur} = \operatorname{Var}(\nabla^2 G)
\]

其值越大，通常表示图像边缘越丰富、越清晰；其值越小，则说明图像更模糊。该指标计算量小，适合边端实时使用。

### NCNN

#### 1. 为什么选择 NCNN

树莓派 4B 的 CPU 与内存资源有限，若直接在其上运行 PyTorch 版大模型，往往难以获得足够帧率与稳定性。因此边端部署需要使用更轻量、推理开销更低的推理框架。NCNN 是腾讯开源的高性能神经网络前向推理框架，专门面向移动端和嵌入式平台优化，支持多种 CPU 架构，并在 ARM 设备上具有较好的运行效率。

相较于在树莓派上直接运行原始训练框架，NCNN 具有以下优势：

- 纯前向推理部署轻量，适合资源受限平台；
- 对 ARM CPU 友好，适合 Raspberry Pi；
- 支持 Vulkan 等硬件加速路径；
- 与 Ultralytics 导出链路兼容，工程迁移成本低；
- 部署时不依赖完整训练环境，减小边端系统复杂度。

因此，本项目采用“训练阶段使用 Ultralytics/PyTorch，边端部署阶段导出为 NCNN”的分层模式。

#### 2. 边端模型导出流程

边端小模型在训练完成后，先以 `.pt` 权重保存，再通过 Ultralytics 提供的导出接口导出为 NCNN 格式：

```bash
python3 models/export_edge.py \
  --weights weights/sh17/yolov8n.pt \
  --imgsz 416 \
  --output-dir weights/sh17/edge_ncnn
```

导出后，边端运行时只保留推理所需结构与参数，以减少运行负担。选择 `416` 作为默认输入尺寸，是在树莓派端检测精度和时延之间做出的折中；若性能压力过大，可进一步降至 `320`。

#### 3. NCNN 在本项目中的角色

在本系统中，NCNN 的主要作用不是提升云端精度，而是确保边端具备“可接受的实时性”。边端负责绝大多数清晰、容易判断的普通帧，因此其推理吞吐能力直接影响系统整体体验。将边端模型导出为 NCNN 后，系统能更容易达到以下目标：

- 单帧推理时延更可控；
- 本地 CPU 占用下降；
- 系统可在没有 CUDA 的树莓派环境中独立运行；
- 为后续把系统真正迁移到纯嵌入式环境打下基础。

### 数据集

#### 1. SH17 数据集简介

本项目的 PPE 检测主数据集选用 SH17。根据参考论文 *SH17: A dataset for human safety and personal protective equipment detection in manufacturing industry*，该数据集包含：

- 8,099 张带标注图像
- 75,994 个目标实例
- 17 个类别

SH17 面向制造业与工业环境下的人体安全与 PPE 检测，而不是仅局限于工地安全帽识别，因此更适合作为本项目的主数据来源。论文指出，该数据集图像来自多样化工业环境，并尽量减少区域与人群偏差；平均每张图像包含约 9.38 个实例，且大量目标面积低于图像面积的 1% 或 5%，说明该数据集对小目标检测具有挑战性。

这与本项目的需求高度一致。我们的系统不仅要识别 `person`，还要识别头部、安全帽、反光背心等尺度较小、易遮挡的目标，因此选用 SH17 能更贴合真实巡检场景。

#### 2. 数据划分与训练设置

SH17 论文中采用如下设置：

- 训练集：80%
- 测试集：20%
- 输入尺寸：640
- 训练轮数：200 epochs
- 数据增强：四图 mosaic 与水平翻转
- 训练方式：基于 MS-COCO 预训练权重进行迁移学习

论文还指出，YOLOv9-e 在约 170 epochs 后性能趋于平台期，因此若后续自训时间受限，可考虑在 150 到 180 epoch 之间提前停止训练，以缩短训练周期。

#### 3. 为什么 SH17 适合本项目

与只包含安全帽或少数类别的数据集相比，SH17 的优势主要在于：

- 类别更丰富，更适合做“人-装备”关联推理；
- 场景更贴近制造业和工业环境，而非单一施工现场；
- 官方提供 benchmark 与权重，复现门槛低；
- 存在大量小目标和复杂场景，适合检验云边协同价值。

SH17 论文中提到，基于该数据集训练的多个 YOLO 模型中，YOLOv9-e 的 mAP@50 达到 70.9%，mAP50-95 达到 48.7%；YOLOv8-x 是表现次优但更成熟稳定的高精度候选模型。因此，本项目主线采用更易部署、更易复用的 YOLOv8 方案，同时将 YOLOv9-e 作为进一步提升精度的备选加分方向。

### 通信架构和协议

#### 1. 通信方式选择

云边协同系统的一个关键工程问题是：边端如何把困难样本发给云端，云端又如何在低复杂度下回传结果。可选方案包括裸 Socket、gRPC、MQTT、HTTP REST 等。

综合开发时间、调试难度、可维护性与演示稳定性，本项目最终选择基于 FastAPI 的 HTTP 通信方案，而不使用 gRPC 或自定义 Socket 协议。原因如下：

- HTTP 协议成熟，调试工具丰富；
- FastAPI 对图片上传与 JSON 返回支持直接；
- Python 端 `httpx.AsyncClient` 与 FastAPI 配合简单；
- 对局域网直连演示足够稳定；
- 开发成本明显低于 gRPC 与自定义二进制协议。

在网络连接上，本系统采用树莓派与笔记本通过网线直连的方式组建小型局域网，减少 Wi-Fi 抖动和外部网络波动影响。推荐静态地址配置为：

- 笔记本：`192.168.10.1`
- 树莓派：`192.168.10.2`

#### 2. 协议流程

云端暴露两个核心接口：

- `GET /health`：用于检测云端模型是否就绪
- `POST /infer`：用于接收边端上传帧并返回推理结果

其中 `POST /infer` 使用 `multipart/form-data` 编码，包含以下字段：

- `frame_id`：帧编号
- `timestamp`：边端采集时间戳
- `edge_summary`：边端结果摘要的 JSON 字符串
- `image`：JPEG 压缩后的当前帧

云端返回 JSON，主要字段包括：

- `frame_id`
- `route`
- `infer_ms`
- `detections`
- `ppe`
- `model_name`
- `device`
- `degraded`

其核心时序可表示为：

```mermaid
sequenceDiagram
    participant Cam as Camera
    participant Edge as Raspberry Pi Edge App
    participant Rule as Routing and PPE Engine
    participant Cloud as FastAPI Cloud Server
    participant GPU as YOLOv8x on RTX 4060
    participant UI as HDMI UI

    Cam->>Edge: Capture frame It
    Edge->>Edge: Run YOLOv8n edge inference
    Edge->>Rule: Detections + blur score + risk state
    alt Accept on edge
        Rule-->>Edge: route = EDGE
        Edge->>UI: Render local result
    else Offload to cloud
        Rule-->>Edge: route = CLOUD
        Edge->>Cloud: POST /infer(frame_id, timestamp, edge_summary, JPEG)
        Cloud->>GPU: Decode image and run YOLOv8x
        GPU-->>Cloud: Detections and PPE review
        Cloud-->>Edge: JSON result
        Edge->>UI: Render cloud-reviewed result
    else Cloud timeout or unreachable
        Cloud--x Edge: timeout / connection error
        Edge->>UI: Render local result with DEGRADED tag
    end
```

#### 3. 通信数据量与延迟分析

设单帧经 JPEG 压缩后大小为 \(S_t\)，网络上传带宽为 \(B_u\)，下载带宽为 \(B_d\)，则通信开销近似为

\[
T_{net} \approx \frac{S_t}{B_u} + \frac{S_{json}}{B_d} + T_{proto}
\]

其中 \(S_{json}\) 为返回 JSON 大小，通常远小于图像大小；\(T_{proto}\) 为应用层处理和协议栈开销。由于返回结果是结构化文本而不是整帧图像，因此回传开销较小，主要瓶颈在于边端上传 JPEG 的时间。

为控制传输时延，本项目采用如下工程策略：

- 上传 JPEG 而不是原始帧；
- 设置 `jpeg_quality = 80`，在画质和大小之间折中；
- 使用 `httpx.AsyncClient` 维持 keep-alive 连接；
- 仅对触发条件的帧发起上传，而非所有帧都上传；
- 云端超时阈值设为 500 ms，超时立即降级为边端输出。

#### 4. 协议设计的工程意义

本项目的通信设计强调“足够专业且不过度复杂”。若课程项目过度追求分布式协议的形式复杂度，反而容易把开发时间消耗在非核心难点上。当前方案的优势在于：

- 与目标检测主任务耦合紧密，能快速实现完整闭环；
- 便于抓包、日志记录、接口调试和结果复现；
- 易于在最终答辩中解释“为什么这样设计”；
- 后续若需要升级为 gRPC 或 WebSocket，也保留了清晰的接口边界。

因此，从课程项目的实现效率、可展示性和工程完整性来看，HTTP + FastAPI + JPEG 上传的方案是合理且性价比很高的选择。

## 参考说明

本章节初稿主要结合以下材料整理：

- `reference/yolov8.pdf`：用于整理 YOLOv8 的结构、训练与损失函数说明
- `reference/sh17.pdf`：用于整理 SH17 数据集的规模、训练设置与 benchmark
- NCNN 官方 GitHub 仓库：[Tencent/ncnn](https://github.com/Tencent/ncnn)
- 本项目当前实现代码：`edge/`、`cloud/`、`common/` 与 `profiles/`

后续若继续完善完整实验报告，建议下一步补写以下章节：

- 系统实现与软硬件环境
- 实验设置与评价指标
- 实验结果与对比分析
- 结果可视化与演示说明
- 总结与展望
