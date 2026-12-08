# -*- coding: utf-8 -*-
"""
SD 放大（Stable Diffusion + ControlNet Tile）本地网页界面
==========================================================
用法：python sd_gui.py
启动后自动在浏览器打开（自动寻找空闲端口），只在本机访问，不对外。

模型已下载到 D:\\sd_models，本程序直接使用本地模型，不再联网。
"""

import logging
import os

import numpy as np
import gradio as gr
import torch
from PIL import Image

from sd_upscale import build_pipeline, sd_tile_refine, sharpen_image, DEFAULT_NEGATIVE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("SD_GUI")

# ---------------- 配置 ----------------
SD_MODEL_DIR = r"D:\sd_models\stable-diffusion-v1-5"
CONTROLNET_DIR = r"D:\sd_models\control_v11f1e_sd15_tile"
TILE = 512          # 分块大小，显存不足可降到 384
OVERLAP = 64        # 分块重叠
GUIDANCE = 7.5      # CFG 引导系数
MAX_INPUT_DIM = 1600  # 超大图自动缩小，防止内存耗尽

# ---------------- 启动时加载模型 ----------------
if not os.path.isdir(SD_MODEL_DIR) or not os.path.isdir(CONTROLNET_DIR):
    log.error("[错误] 未找到模型，请确认已下载到 D:\\sd_models。")
    log.error("[提示] 等模型下载完成后再运行本程序。")
    raise SystemExit(1)

if not torch.cuda.is_available():
    log.error("[错误] 未检测到 CUDA，SD 放大需要 NVIDIA 显卡。")
    raise SystemExit(1)

device = torch.device("cuda")
log.info("[设备] 使用 GPU：%s", torch.cuda.get_device_name(0))
pipe = build_pipeline(SD_MODEL_DIR, CONTROLNET_DIR, device, torch.float16, local_files_only=True)
log.info("[就绪] 模型加载完成，可以开始放大。")


# ---------------- 处理逻辑 ----------------
def _limit_size(image_pil, max_dim):
    """超大图自动缩小，防止内存耗尽。返回 (图像, 是否发生了缩放)。"""
    w, h = image_pil.size
    if max(w, h) <= max_dim:
        return image_pil, False
    s = max_dim / float(max(w, h))
    r = image_pil.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.LANCZOS)
    log.info("[预处理] 图片过大，已缩小到 %dx%d 以保证内存稳定。", r.size[0], r.size[1])
    return r, True


def upscale(image, scale_choice, strength, steps, prompt, negative_prompt, sharpen_strength):
    """Gradio 回调：接收 RGB 图像，返回 (原图, 放大后)。"""
    if image is None:
        raise gr.Error("请先上传一张图片")

    scale = int(str(scale_choice).replace("x", "").strip())
    sharpen_strength = float(sharpen_strength)
    pil = Image.fromarray(image).convert("RGB")
    log.info("[处理] 收到请求：%dx，输入尺寸 %dx%d，锐化强度 %.2f",
             scale, pil.size[0], pil.size[1], sharpen_strength)

    pil, resized = _limit_size(pil, MAX_INPUT_DIM)
    if resized:
        gr.Info("图片过大，已自动缩小到安全尺寸后再放大。")

    if scale > 1:
        w, h = pil.size
        pil = pil.resize((w * scale, h * scale), Image.LANCZOS)
        log.info("[预处理] 已插值放大到 %dx%d（%dx）。", pil.size[0], pil.size[1], scale)

    log.info("[处理] 开始 SD 分块放大（strength=%.2f, steps=%d）...", strength, steps)
    result = sd_tile_refine(
        pipe, pil, prompt, negative_prompt,
        TILE, OVERLAP, strength, GUIDANCE, steps, 1.0, None, device,
    )

    # 输出前做轻微锐化，增强高频边缘
    if sharpen_strength > 0.0:
        result = sharpen_image(result, sharpen_strength)

    log.info("[完成] 放大完成，输出 %dx%d。", result.size[0], result.size[1])

    return image, np.asarray(result)


# ---------------- 界面 ----------------
CSS = """
.gradio-container { max-width: 1120px !important; margin-left: auto !important; margin-right: auto !important; }
.main-title {
    text-align: center; font-size: 2.6rem !important; font-weight: 800 !important;
    background: linear-gradient(90deg, #0ea5e9, #6366f1, #a855f7);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent; color: transparent;
    margin-bottom: 4px !important;
}
.main-subtitle { text-align: center; color: #6b7280 !important; margin-top: 0 !important; }
.local-note {
    text-align: center; background: #ecfeff; color: #0e7490;
    border-radius: 12px; padding: 10px 16px; margin: 12px 0 20px !important;
    font-weight: 500;
}
.result-caption { text-align: center; color: #374151; font-weight: 600; margin-top: 8px; }
"""

with gr.Blocks(
    title="SD 放大 · 本地高清放大",
) as demo:
    gr.HTML(
        """
        <div class="main-title">🪄 SD 放大</div>
        <div class="main-subtitle">Stable Diffusion + ControlNet Tile · 本地 GPU 高清放大</div>
        <div class="local-note">🔒 仅本机访问（127.0.0.1）· 模型已存 D 盘，无需联网</div>
        """
    )

    with gr.Row():
        with gr.Column(scale=1, min_width=340):
            input_image = gr.Image(type="numpy", label="① 上传图片", height=300)
            scale_dropdown = gr.Dropdown(["2x", "4x"], value="2x", label="② 放大倍数")
            strength_slider = gr.Slider(0.1, 0.9, value=0.4, step=0.05,
                                        label="③ 重绘强度（越高细节越多、越易变样）")
            steps_slider = gr.Slider(15, 50, value=25, step=1,
                                     label="④ 采样步数（越大越慢、越精细）")
            prompt = gr.Textbox(value="masterpiece, best quality, ultra detailed, sharp focus",
                                label="⑤ 提示词（建议英文，描述画面内容）")
            negative = gr.Textbox(value=DEFAULT_NEGATIVE, label="⑥ 负面提示词")
            sharpen_slider = gr.Slider(
                0.0, 1.0, value=0.6, step=0.05,
                label="⑦ 边缘锐化强度（0 为不锐化）",
            )
            start_btn = gr.Button("🚀 开始放大", variant="primary", size="lg")

    with gr.Row():
        with gr.Column(scale=1):
            gr.HTML('<div class="result-caption">🖼️ 原图</div>')
            out_original = gr.Image(label="原图", interactive=False)
        with gr.Column(scale=1):
            gr.HTML('<div class="result-caption">✨ 放大后的高清图</div>')
            out_upscaled = gr.Image(label="放大后的高清图", interactive=False)

    start_btn.click(
        fn=upscale,
        inputs=[input_image, scale_dropdown, strength_slider, steps_slider, prompt, negative, sharpen_slider],
        outputs=[out_original, out_upscaled],
    )


# 只绑定本机，不对外；inbrowser=True 启动后自动打开浏览器
# theme / css 在 Gradio 6 中已移至 launch()；不再固定端口，自动寻找空闲端口
demo.launch(
    server_name="127.0.0.1",
    inbrowser=True,
    theme=gr.themes.Soft(primary_hue="indigo"),
    css=CSS,
)
