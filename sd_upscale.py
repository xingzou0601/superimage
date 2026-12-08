# -*- coding: utf-8 -*-
"""
SD 放大：Stable Diffusion + ControlNet Tile 本地超分辨率
==========================================================

原理：先用普通插值（Lanczos）把图放大到目标尺寸，再用 Stable Diffusion
     的 img2img + ControlNet Tile 逐块"重绘细节"，得到比纯插值更真实、
     更锐利的高清大图。这就是社区常说的 "SD 放大 / Ultimate SD Upscale"
     的简化版。

首次运行会自动下载约 5GB 模型：
  - 底模：runwayml/stable-diffusion-v1-5   （约 4GB）
  - 控制：lllyasviel/control_v11f1e_sd15_tile（约 1.4GB）

国内网络建议先设置 HuggingFace 镜像再运行：
  Windows CMD:  set HF_ENDPOINT=https://hf-mirror.com
  PowerShell:   $env:HF_ENDPOINT="https://hf-mirror.com"

用法示例：
  python sd_upscale.py --input 照片.jpg --scale 2 --prompt "一只猫, 高清细节"
  python sd_upscale.py --input 照片.jpg --scale 4 --strength 0.45
  python sd_upscale.py --input 照片.jpg --model D:/models/sd15 --controlnet D:/models/control_tile

说明：
  - 必须要有 NVIDIA 显卡（CUDA），纯 CPU 会慢到不可用。
  - SD 放大建议每次 2x；4x 会切更多块、更慢、更吃显存。
  - 提示词描述得越接近画面内容，细节补得越准。
"""

import argparse
import logging
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageFilter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("SD_Upscale")

DEFAULT_MODEL = "runwayml/stable-diffusion-v1-5"
DEFAULT_CONTROLNET = "lllyasviel/control_v11f1e_sd15_tile"
DEFAULT_NEGATIVE = (
    "blurry, low quality, worst quality, jpeg artifacts, noise, "
    "oversharpened, deformed, bad anatomy, watermark, text"
)


def build_pipeline(model_id, controlnet_id, device, dtype, local_files_only=False):
    """加载 ControlNet Tile + SD1.5 底模，返回 img2img 管道。"""
    from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline

    log.info("[模型] 正在加载 ControlNet Tile 模型：%s", controlnet_id)
    controlnet = ControlNetModel.from_pretrained(
        controlnet_id, torch_dtype=dtype, local_files_only=local_files_only
    )

    log.info("[模型] 正在加载 SD 底模：%s", model_id)
    # 不同 diffusers 版本对 safety_checker 参数支持不同，做一下兼容
    try:
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            model_id,
            controlnet=controlnet,
            torch_dtype=dtype,
            safety_checker=None,
            local_files_only=local_files_only,
        )
    except TypeError:
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            model_id,
            controlnet=controlnet,
            torch_dtype=dtype,
            local_files_only=local_files_only,
        )

    # 保险起见再次禁用安全检测，避免正常照片被误判成黑图
    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None

    pipe = pipe.to(device)
    pipe.enable_attention_slicing()   # 降低显存占用
    try:
        pipe.enable_vae_tiling()      # VAE 分块解码，避免大图爆显存
    except AttributeError:
        # 新版 diffusers 可能改名/移除了该方法，退回到直接给 VAE 开分块
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
    log.info("[模型] 模型加载完成（device=%s, dtype=%s）", device, dtype)
    return pipe


def _run_pipe(pipe, **kwargs):
    """调用管道并兼容不同版本返回结构的差异。"""
    out = pipe(**kwargs)
    images = out.images if hasattr(out, "images") else out
    return images[0]


def _axis_mask(seg_start, own_start, own_end, seg_end):
    """
    构造一维羽化掩码：主区域权重为 1，向两侧重叠区线性衰减到 0。
    这样分块拼接时边界平滑，且图像最外侧边缘不会变暗。
    """
    n = seg_end - seg_start
    mask = np.ones(n, dtype=np.float32)
    if own_start > seg_start:
        mask[: own_start - seg_start] = np.linspace(0.0, 1.0, own_start - seg_start)
    if seg_end > own_end:
        mask[own_end - seg_start:] = np.linspace(1.0, 0.0, seg_end - own_end)
    return mask


def sd_tile_refine(pipe, image, prompt, negative_prompt, tile, overlap,
                   strength, guidance_scale, steps, control_scale, seed, device):
    """对一张已放大的 PIL 图像做分块 SD 重绘，返回新的 PIL 图像。"""
    W, H = image.size
    acc = np.zeros((H, W, 3), dtype=np.float32)
    weight = np.zeros((H, W), dtype=np.float32)

    xs = list(range(0, W, tile))
    ys = list(range(0, H, tile))
    total = len(xs) * len(ys)
    log.info("[处理] 目标尺寸 %dx%d，共切分 %d 个分块（tile=%d, overlap=%d）",
             W, H, total, tile, overlap)

    idx = 0
    for x in xs:
        for y in ys:
            idx += 1
            x0 = max(0, x - overlap)
            y0 = max(0, y - overlap)
            x1 = min(W, x + tile + overlap)
            y1 = min(H, y + tile + overlap)

            log.info("[处理] 正在重绘分块 %d/%d (左上角 %d,%d，尺寸 %dx%d)",
                     idx, total, x0, y0, x1 - x0, y1 - y0)

            tile_img = image.crop((x0, y0, x1, y1))

            generator = None
            if seed is not None:
                generator = torch.Generator(device=device).manual_seed(seed + idx)

            out_tile = _run_pipe(
                pipe,
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=tile_img,
                control_image=tile_img,
                strength=strength,
                guidance_scale=guidance_scale,
                num_inference_steps=steps,
                controlnet_conditioning_scale=control_scale,
                generator=generator,
            )
            # diffusers 会把输入重采样到 8 的倍数（如 500->496），这里拉回原分块尺寸
            if out_tile.size != tile_img.size:
                out_tile = out_tile.resize(tile_img.size, Image.LANCZOS)
            out_arr = np.asarray(out_tile, dtype=np.float32)

            # 羽化掩码：主区域权重 1，重叠区线性过渡，图像边界保持 1（不会变暗）
            xmask = _axis_mask(x0, x, min(x + tile, W), x1)
            ymask = _axis_mask(y0, y, min(y + tile, H), y1)
            mask = ymask[:, None] * xmask[None, :]

            acc[y0:y1, x0:x1] += out_arr * mask[..., None]
            weight[y0:y1, x0:x1] += mask

    result = acc / np.maximum(weight[..., None], 1e-6)
    result = np.clip(result, 0, 255).astype(np.uint8)
    log.info("[处理] 分块重绘全部完成。")
    return Image.fromarray(result)


def sharpen_image(image, amount):
    """
    对 PIL 图像做非锐化掩蔽（Unsharp Masking）锐化，增强高频边缘。

    amount：锐化强度，0.0~1.0（0 表示不锐化，越大越锐利）。
    使用较小的 threshold 抑制平坦区域的噪点，只增强真正的边缘。
    """
    amount = float(amount or 0.0)
    if amount <= 0.0:
        return image
    # PIL UnsharpMask: result = orig + (orig - blur) * (percent / 100)
    # 把 0~1 的强度映射为 0~150 的 percent；radius / percent / threshold 必须都是 int
    radius = int(2)                    # 固定半径，聚焦细节边缘
    percent = int(amount * 150.0)      # 随滑块变动的锐化强度（转成整数）
    threshold = int(2)                 # 抑制平坦区域噪点
    return image.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))


def main():
    parser = argparse.ArgumentParser(description="SD 放大：Stable Diffusion + ControlNet Tile 本地超分")
    parser.add_argument("--input", required=True, help="输入图片路径")
    parser.add_argument("--output", default=None, help="输出图片路径（默认 原图名_sd.png）")
    parser.add_argument("--scale", type=int, default=2, choices=[1, 2, 3, 4],
                        help="放大倍数（默认 2，建议每次 2x）")
    parser.add_argument("--prompt", default="masterpiece, best quality, ultra detailed, sharp focus",
                        help="描述图片内容的正向提示词（描述越准效果越好）")
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE, help="负向提示词")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="SD 底模（HF id 或本地路径）")
    parser.add_argument("--controlnet", default=DEFAULT_CONTROLNET, help="ControlNet Tile 模型（HF id 或本地路径）")
    parser.add_argument("--tile", type=int, default=512, help="分块大小（默认 512，显存不足可降到 384）")
    parser.add_argument("--overlap", type=int, default=64, help="分块重叠像素（默认 64）")
    parser.add_argument("--strength", type=float, default=0.40, help="重绘强度 0~1（默认 0.4，越大改动越多）")
    parser.add_argument("--steps", type=int, default=30, help="采样步数（默认 30）")
    parser.add_argument("--guidance", type=float, default=7.5, help="CFG 引导系数（默认 7.5）")
    parser.add_argument("--control-scale", type=float, default=1.0, help="ControlNet 强度（默认 1.0）")
    parser.add_argument("--seed", type=int, default=None, help="随机种子（默认随机）")
    parser.add_argument("--fp32", action="store_true", help="用 FP32 而非 FP16（更吃显存，兼容性更好）")
    parser.add_argument("--local-files-only", action="store_true", help="只使用本地已缓存的模型，不联网下载")
    args = parser.parse_args()

    # 1) 设备检查：SD 放大必须用 GPU
    if not torch.cuda.is_available():
        log.error("[错误] 未检测到可用 CUDA。SD 放大在纯 CPU 上慢到不可用，请先配置好 NVIDIA CUDA 环境。")
        sys.exit(1)
    device = torch.device("cuda")
    dtype = torch.float32 if args.fp32 else torch.float16
    log.info("[设备] 使用 GPU：%s", torch.cuda.get_device_name(0))

    # 2) 加载模型
    pipe = build_pipeline(args.model, args.controlnet, device, dtype, args.local_files_only)

    # 3) 读取输入图片
    if not os.path.exists(args.input):
        log.error("[错误] 找不到输入图片：%s", args.input)
        sys.exit(1)
    image = Image.open(args.input).convert("RGB")
    w, h = image.size
    log.info("[图片] 输入尺寸：%dx%d", w, h)

    # 4) 先普通插值放大到目标尺寸
    if args.scale > 1:
        image = image.resize((w * args.scale, h * args.scale), Image.LANCZOS)
        log.info("[预处理] 已用 Lanczos 插值放大到 %dx%d（%dx）",
                 image.size[0], image.size[1], args.scale)

    # 5) SD 分块重绘细节
    image = sd_tile_refine(
        pipe, image, args.prompt, args.negative_prompt,
        args.tile, args.overlap, args.strength, args.guidance,
        args.steps, args.control_scale, args.seed, device,
    )

    # 6) 保存
    output_path = args.output
    if output_path is None:
        stem, _ = os.path.splitext(args.input)
        output_path = f"{stem}_sd.png"
    image.save(output_path)
    log.info("[完成] 已保存结果：%s", os.path.abspath(output_path))


if __name__ == "__main__":
    main()
