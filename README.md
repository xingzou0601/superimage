# ✨ SuperImg

> **一键把模糊小图变成高清大图** —— Real-ESRGAN 极速超分 + Stable Diffusion 极限重绘，本地 GPU 加速，防爆显存，画质肉眼可见的提升。

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Gradio-4%2B-FF7C00" alt="Gradio">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Real--ESRGAN-x4-brightgreen" alt="Real-ESRGAN">
  <img src="https://img.shields.io/badge/Stable%20Diffusion-1.5-6C5CE7" alt="Stable Diffusion">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-lightgrey" alt="Platform">
</p>

---

## 📖 项目简介

**SuperImg** 是一个本地优先的图像超分辨率（Super-Resolution）工具集，把两类最强方案整合到了一起：

| 方案 | 技术路线 | 适合场景 | 速度 |
| --- | --- | --- | --- |
| 🚀 **极速超分** | Real-ESRGAN（SRVGG / RRDB） | 动漫、插画、壁纸、照片、山水画 | 秒级出图 |
| 🪄 **极限重绘** | Stable Diffusion + ControlNet Tile | 需要"凭空补细节"的真实照片、老照片 | 分块重绘，较慢但更真实 |

无论你是想**快速无损放大动漫图**，还是想把一张**老照片重绘成高清大片**，SuperImg 都能一键搞定。

---

## 🔥 核心亮点

- **⚡ 本地 GPU 加速**：自动检测 CUDA，FP16 半精度推理，显存占用直接减半；无显卡时自动回退 CPU，云端也能跑。
- **🧩 防爆显存切片（Tiling）**：内置 `tile` 分块处理 + `tile_pad`/`pre_pad` 填充，超大图自动切成小块逐块推理，显存不够也能稳定出图，再也不用怕 OOM。
- **🎨 边缘锐化滑块**：超分后叠加 Unsharp Masking（非锐化掩蔽）/ Laplacian 锐化，强度 0~1 自由调节，细节边缘更锐、噪点更少。
- **🎭 四合一模型库**：动漫 v3 / 动漫 6B / 通用 v3 / 通用 x4plus，一键切换，覆盖二次元、插画、壁纸、古风山水画、照片等全场景。
- **🪄 SD 极限重绘**：ControlNet Tile 分块重绘 + 羽化拼接，边界无缝、全局一致，比纯插值放大真实得多。
- **🌐 断点级下载**：权重缺失时自动下载，GitHub 官方源失败自动回退国内镜像（`ghfast.top` / `gh-proxy.com` / `ghproxy.net`）。
- **🖥️ 双界面 + 命令行**：Gradio 网页界面、tkinter 弹窗选图、纯命令行三种玩法，Windows 还配好了 `.bat` 一键启动。

---

## 📸 效果展示

<!--
  ⬇️ 请把对比图放到 assets/ 目录，重命名为下面的文件名（或直接替换下方图片路径）。
  图片建议：左右两张分辨率一致、内容相同的「低清原图 vs 超分后」。
-->

### ① Real-ESRGAN 极速超分（4×）

| 原图（低清） | 超分后（高清） |
| :---: | :---: |
| ![插入原图](assets/before.jpg) | ![插入超分图](assets/after.jpg) |

### ② SD 极限重绘（细节补全）

| 原图 | SD 重绘后 |
| :---: | :---: |
| ![插入原图](assets/before-sd.jpg) | ![插入超分图](assets/after-sd.jpg) |

> 📌 **使用前**：把你的对比图命名为 `before.jpg`、`after.jpg`（以及可选的 `before-sd.jpg`、`after-sd.jpg`）放入 `assets/` 目录即可，上表会自动显示。

---

## 🚀 快速开始

### 0️⃣ 前置要求

- Python 3.8+
- （推荐）NVIDIA 显卡 + CUDA，用于 GPU 加速；无显卡也可用 CPU（较慢）
- SD 重绘功能**必须**有 NVIDIA 显卡

### 1️⃣ 安装依赖

**① 极速超分（Real-ESRGAN）— 本地 GPU 版**

```bash
# 先安装与显卡匹配的 CUDA 版 PyTorch（示例为 CUDA 12.1，请到 pytorch.org 选对应命令）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 再装其余依赖
pip install -r requirements-local.txt
```

> 验证 GPU 是否可用：`python -c "import torch; print(torch.cuda.is_available())"` 输出 `True` 即可。

**② 极速超分（Real-ESRGAN）— 云端 / 纯 CPU 版**

```bash
pip install -r requirements.txt
```

**③ 极限重绘（Stable Diffusion + ControlNet Tile）**

```bash
# 前提：已装好 CUDA 版 PyTorch
pip install -r requirements-sd.txt
```

### 2️⃣ 下载权重文件

**Real-ESRGAN 权重（放到 `weights/` 文件夹）**

首次运行会自动下载；也可手动下载后放入 `weights/`：

| 文件 | 用途 |
| --- | --- |
| `realesr-animevideov3.pth` | 动漫 / 插画（默认） |
| `RealESRGAN_x4plus_anime_6B.pth` | 动漫，线条更锐 |
| `realesr-general-x4v3.pth` | 通用（照片、山水画、写意） |
| `RealESRGAN_x4plus.pth` | 通用（照片、人脸） |

> 完整下载地址见 [`weights/README.md`](weights/README.md)。

**SD 模型（下载到 D 盘，约 5GB）**

```bash
python download_models.py
```

> 会从 ModelScope 下载 SD 1.5 与 ControlNet Tile 到 `D:\sd_models\`（首次约 5GB，请耐心等待）。

### 3️⃣ 运行

| 功能 | 命令 | 界面 |
| --- | --- | --- |
| 🚀 极速超分（本地） | `python main.py` | tkinter 弹窗选图 / 命令行 |
| 🚀 极速超分（网页） | `python app.py` | Gradio 网页（默认端口 7860） |
| 🪄 极限重绘（本地） | `python sd_gui.py` | Gradio 网页（自动选端口） |

Windows 用户也可以直接双击：

- `启动高清放大.bat` —— 启动 Real-ESRGAN 网页界面
- `启动SD放大.bat` —— 启动 SD 极限重绘网页界面

**命令行示例**

```bash
# Real-ESRGAN：指定图片、放大倍数、防爆显存切块
python main.py --input 照片.jpg --outscale 4 --tile 256

# SD 极限重绘：2x 放大 + 描述画面内容
python sd_upscale.py --input 照片.jpg --scale 2 --prompt "一只猫, 高清细节" --strength 0.45
```

---

## 📁 项目结构

```
SuperImg/
├── app.py                 # Real-ESRGAN Gradio 网页（云端 / CPU）
├── core.py                # Real-ESRGAN 核心引擎（模型库 / 下载 / 锐化 / 切片）
├── main.py                # Real-ESRGAN 本地 tkinter 弹窗 + 命令行
├── sd_gui.py              # SD 极限重绘 Gradio 网页（本地 / GPU）
├── sd_upscale.py          # SD + ControlNet Tile 核心引擎 + 命令行
├── download_models.py     # 下载 SD 1.5 + ControlNet Tile 到 D 盘
├── requirements.txt       # 云端纯 CPU 依赖
├── requirements-local.txt # 本地 Real-ESRGAN 依赖
├── requirements-sd.txt    # SD 极限重绘依赖
├── weights/               # 模型权重（已忽略，不入库，见 weights/README.md）
├── assets/                # README 展示图
├── 启动高清放大.bat        # Windows 一键启动（Real-ESRGAN）
└── 启动SD放大.bat          # Windows 一键启动（SD）
```

---

## 🎛️ 参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--outscale` | `4.0` | 放大倍数 |
| `--tile` | `512` | 切片大小，显存不足（OOM）时降到 `256` |
| `--model` | `realesr-animevideov3` | 模型选择（动漫/通用） |
| `--strength` | `0.40` | SD 重绘强度（越大改动越多、细节越多） |
| `--steps` | `30` | SD 采样步数（越大越精细、越慢） |
| 锐化滑块 | `0.6` | 边缘锐化强度（0~1，0 为不锐化） |

---

## 📜 License

本项目采用 [MIT](LICENSE) 协议开源（如改用其他协议，请同步更新顶部徽章并补充 `LICENSE` 文件）。

> 依赖的模型与权重版权归各自原作者所有：Real-ESRGAN © [xinntao](https://github.com/xinntao/Real-ESRGAN)、Stable Diffusion © [Stability AI](https://stability.ai/)、ControlNet © [lllyasviel](https://github.com/lllyasviel/ControlNet)。

---

## 🙏 致谢

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) — 极速超分核心
- [BasicSR](https://github.com/XPixelGroup/BasicSR) — 底层网络结构
- [Stable Diffusion](https://github.com/CompVis/stable-diffusion) / [diffusers](https://github.com/huggingface/diffusers) — SD 重绘
- [ControlNet](https://github.com/lllyasviel/ControlNet) — Tile 分块控制
- [Gradio](https://github.com/gradio-app/gradio) — 网页界面
