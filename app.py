# -*- coding: utf-8 -*-
"""
Real-ESRGAN 云端图片高清放大（Gradio 网页版）
================================================

部署步骤：
    1) 将 app.py、core.py、requirements.txt 一起上传到云端
       （建议把本地已有的 weights/RealESRGAN_x4plus.pth 也一并上传，
         缺失时程序会在启动阶段自动下载）
    2) pip install -r requirements.txt
    3) python app.py
    4) 浏览器访问 http://<服务器IP>:7860

说明：
    - 云端没有显卡，本程序【强制使用 CPU】，处理速度较慢，请耐心等待。
    - 为防止云端内存耗尽崩溃，超大图片会自动缩小到安全尺寸后再放大。
"""

import logging
import os

import cv2
import gradio as gr

from core import (
    log,
    MODELS,
    DEFAULT_MODEL_KEY,
    model_path,
    model_choices,
    download_model,
    select_device,
    get_upsampler,
    enhance_image,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# ---------------- 云端配置 ----------------
MAX_INPUT_DIM = 1500   # 超大图自动缩小到该尺寸以内，防止云端内存耗尽崩溃
TILE = 256             # CPU 上切块更小，降低峰值内存

# ---------------- 初始化（模型按需下载、加载并缓存） ----------------
log.info("[部署] 正在初始化 Real-ESRGAN 云端服务（纯 CPU）...")

device, use_half = select_device(force_cpu=True)

# 启动时把默认模型先下载好，避免第一次请求还要等下载；其余模型在选择后按需下载
default_path = model_path(DEFAULT_MODEL_KEY)
if not os.path.exists(default_path):
    log.warning("[模型] 未找到默认模型权重，开始下载：%s", default_path)
    download_model(DEFAULT_MODEL_KEY)
else:
    log.info("[模型] 默认模型权重已存在：%s", default_path)

log.info("[部署] 服务就绪（模型将在处理时按需加载）。")


# ---------------- 处理逻辑 ----------------
def _limit_size(image, max_dim: int):
    """超大图自动缩小，防止内存耗尽。返回 (图像, 是否发生了缩放)。"""
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image, False
    scale = max_dim / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    log.info("[预处理] 图片过大（%dx%d），已自动缩小到 %dx%d 以保证云端内存稳定。", w, h, new_w, new_h)
    return resized, True


def upscale(image, model_key, scale_choice, sharpen_strength):
    """Gradio 回调：接收 RGB 图像，返回 (原图, 放大后) 两张 RGB 图像。"""
    if image is None:
        raise gr.Error("请先上传一张图片")

    # 灰度图转成 3 通道，避免后续取 shape[2] 报错
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    scale = int(str(scale_choice).replace("x", "").strip())
    sharpen_strength = float(sharpen_strength)
    model_key = str(model_key)
    log.info(
        "[处理] 收到请求：模型=%s，放大 %dx，输入尺寸 %dx%d，锐化强度 %.2f",
        model_key, scale, image.shape[1], image.shape[0], sharpen_strength,
    )

    # 尺寸保护：超大图自动压缩，防止把云端内存撑爆
    image, was_resized = _limit_size(image, MAX_INPUT_DIM)
    if was_resized:
        gr.Info("图片过大，已自动压缩到安全尺寸后再放大。")

    # 确保所选模型权重已下载
    if not os.path.exists(model_path(model_key)):
        log.warning("[模型] 未找到权重，开始下载：%s", model_key)
        download_model(model_key)

    # Gradio 给的是 RGB，Real-ESRGAN 内部约定是 BGR
    if image.ndim == 3 and image.shape[2] == 4:
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
    else:
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    log.info("[处理] 正在推理（CPU，请耐心等待）...")
    try:
        upsampler = get_upsampler(model_key, device, use_half, TILE)
        out_bgr = enhance_image(img_bgr, upsampler, scale, sharpen_amount=sharpen_strength)
    except RuntimeError as exc:
        log.error("[错误] 推理过程出错：%s", exc)
        raise gr.Error("处理失败，请尝试上传更小的图片。") from exc

    out_h, out_w = out_bgr.shape[:2]
    log.info("[处理] 处理完成，输出尺寸 %dx%d", out_w, out_h)

    if out_bgr.ndim == 3 and out_bgr.shape[2] == 4:
        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGRA2RGBA)
    else:
        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)

    return image, out_rgb


# ---------------- 界面 ----------------
CSS = """
.gradio-container { max-width: 1080px !important; margin-left: auto !important; margin-right: auto !important; }
.main-title {
    text-align: center; font-size: 2.6rem !important; font-weight: 800 !important;
    background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent; color: transparent;
    margin-bottom: 4px !important;
}
.main-subtitle { text-align: center; color: #6b7280 !important; margin-top: 0 !important; }
.cloud-note {
    text-align: center; background: #eef2ff; color: #4338ca;
    border-radius: 12px; padding: 10px 16px; margin: 12px 0 20px !important;
    font-weight: 500;
}
.result-caption { text-align: center; color: #374151; font-weight: 600; margin-top: 8px; }
"""

with gr.Blocks(
    title="Real-ESRGAN 图片高清放大",
) as demo:
    gr.HTML(
        """
        <div class="main-title">✨ 图片高清放大器</div>
        <div class="main-subtitle">基于 Real-ESRGAN · 一键 2x / 4x 超分辨率</div>
        <div class="cloud-note">☁️ 云端 CPU 推理 · 处理较慢，请耐心等待</div>
        """
    )

    with gr.Row():
        with gr.Column(scale=1, min_width=320):
            input_image = gr.Image(
                type="numpy",
                label="① 上传图片",
                height=320,
            )
            model_dropdown = gr.Dropdown(
                choices=model_choices(),
                value=DEFAULT_MODEL_KEY,
                label="② 选择模型（二次元/插画/山水画/照片）",
            )
            scale_dropdown = gr.Dropdown(
                choices=["2x", "4x"],
                value="4x",
                label="③ 选择放大倍数",
            )
            sharpen_slider = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                value=0.6,
                step=0.05,
                label="④ 边缘锐化强度",
            )
            start_btn = gr.Button("🚀 开始放大", variant="primary", size="lg")
            gr.Markdown("💡 动漫/插画选「动漫」模型，山水画/写意选「通用 v3」；放大后可在结果图右上角下载。")

    with gr.Row():
        with gr.Column(scale=1):
            gr.HTML('<div class="result-caption">🖼️ 原图</div>')
            out_original = gr.Image(label="原图", interactive=False)
        with gr.Column(scale=1):
            gr.HTML('<div class="result-caption">✨ 放大后的高清图</div>')
            out_upscaled = gr.Image(label="放大后的高清图", interactive=False)

    start_btn.click(
        fn=upscale,
        inputs=[input_image, model_dropdown, scale_dropdown, sharpen_slider],
        outputs=[out_original, out_upscaled],
    )


# 云端部署：监听 0.0.0.0，端口优先取环境变量 PORT（兼容 HuggingFace Spaces 等平台）
# theme / css 在 Gradio 6 中已移至 launch()
# 本地双击启动（未设置 PORT）时自动打开浏览器；云端部署（设置了 PORT）不自动开
port = int(os.environ.get("PORT", "7860"))
demo.launch(
    server_name="0.0.0.0",
    server_port=port,
    inbrowser="PORT" not in os.environ,
    theme=gr.themes.Soft(primary_hue="violet"),
    css=CSS,
)
