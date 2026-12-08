# -*- coding: utf-8 -*-
"""
Real-ESRGAN 本地图片超分辨率（画质提升）图形化工具
====================================================

功能：运行后弹出文件选择窗口，选中图片后用 Real-ESRGAN_x4plus 模型放大 4 倍，
     结果自动保存到原图所在文件夹，文件名追加 _upscaled.png 后缀。

快速开始：
    1) pip install -r requirements-local.txt
    2) python main.py                       # 弹出窗口选择图片（可多选）
    3) 处理结果自动保存，例如 照片.jpg -> 照片_upscaled.png

也可以继续用命令行模式（不弹窗）：
    python main.py --input 照片.jpg                          # 自动存为 照片_upscaled.png
    python main.py --input 照片.jpg --output 高清.png        # 指定输出路径
    python main.py --tile 256                                # 显存不足(OOM)时用更小切块
    python main.py --model-path D:/models/RealESRGAN_x4plus.pth
"""

import argparse
import logging
import os
import sys

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
except ImportError:  # 极少数精简环境可能没有 tkinter，回退到命令行
    tk = None

from core import (
    log,
    MODELS,
    DEFAULT_MODEL_KEY,
    model_path,
    download_model,
    select_device,
    load_upsampler,
    enhance_image,
    imread_unicode,
    imwrite_unicode,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# 文件选择窗口支持的格式
FILETYPES = [
    ("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
    ("JPEG", "*.jpg *.jpeg"),
    ("PNG", "*.png"),
    ("所有文件", "*.*"),
]


# ---------------- 工具函数 ----------------
def process_one_image(input_path: str, upsampler, outscale: float, output_path: str = None):
    """
    处理单张图片：读取 -> 超分 -> 保存。
    未指定 output_path 时，自动存为「原图同目录 + 原文件名 + _upscaled.png」。
    成功返回输出路径，失败返回 None。
    """
    if not os.path.exists(input_path):
        log.error("[错误] 找不到输入图片：%s", input_path)
        return None

    log.info("[图片] 正在读取输入图片：%s", input_path)
    img = imread_unicode(input_path)
    if img is None:
        log.error("[错误] 无法读取图片（格式不支持或文件损坏）：%s", input_path)
        return None
    h, w = img.shape[:2]
    log.info("[图片] 输入尺寸：%d x %d（宽 x 高）", w, h)

    log.info("[处理] 正在处理 %s，目标放大 %.1f 倍...", os.path.basename(input_path), outscale)
    try:
        output = enhance_image(img, upsampler, outscale)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            log.error("[错误] CUDA 显存不足（OOM）！")
            log.error("[建议] 请改用更小的切块重试：python main.py --tile 256 --input 图片路径")
        else:
            log.error("[错误] 推理过程出错：%s", exc)
        return None

    out_h, out_w = output.shape[:2]
    log.info("[处理] 处理完成，输出尺寸：%d x %d（宽 x 高）", out_w, out_h)

    # 生成输出路径并保存
    if output_path is None:
        stem, _ = os.path.splitext(input_path)
        output_path = f"{stem}_upscaled.png"
    if not imwrite_unicode(output_path, output):
        log.error("[错误] 保存图片失败：%s", output_path)
        return None
    log.info("[完成] 已保存结果：%s", os.path.abspath(output_path))
    return output_path


def run_gui(upsampler, outscale: float) -> None:
    """图形界面模式：弹窗选图（可多选），逐张处理，结束后询问是否继续。"""
    if tk is None:
        log.error("[错误] 当前环境没有 tkinter，无法弹出文件选择窗口。")
        log.error("[提示] 可改用命令行模式：python main.py --input 图片路径")
        return

    root = tk.Tk()
    root.withdraw()          # 隐藏主窗口，只保留系统文件对话框
    root.attributes("-topmost", True)  # 让对话框置顶，避免被其他窗口挡住
    try:
        while True:
            paths = filedialog.askopenfilenames(
                title="选择要放大的图片（可按住 Ctrl 多选）",
                filetypes=FILETYPES,
            )
            if not paths:
                log.info("[提示] 未选择图片，程序结束。")
                break

            success = 0
            for p in paths:
                if process_one_image(p, upsampler, outscale):
                    success += 1

            log.info("[完成] 本次共处理 %d 张，成功 %d 张。", len(paths), success)
            if not messagebox.askyesno(
                "处理完成",
                f"本次共处理 {len(paths)} 张，成功 {success} 张。\n\n是否继续处理其他图片？",
            ):
                log.info("[提示] 程序结束。")
                break
    finally:
        root.destroy()


# ---------------- 主流程 ----------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-ESRGAN 本地图片超分辨率（4 倍放大）图形化工具"
    )
    parser.add_argument(
        "--input", default=None,
        help="输入图片路径。指定后进入命令行模式（不弹窗），默认弹窗选择。",
    )
    parser.add_argument(
        "--output", default=None,
        help="输出图片路径（仅命令行模式）。不指定则自动在输入旁生成 _upscaled.png。",
    )
    parser.add_argument("--outscale", type=float, default=4.0, help="放大倍数（默认 4.0）")
    parser.add_argument(
        "--tile", type=int, default=512,
        help="切块大小，防爆显存（默认 512，OOM 时改用 256）",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL_KEY,
        choices=list(MODELS.keys()),
        help="使用的模型（默认 %s）：%s" % (DEFAULT_MODEL_KEY, " / ".join(MODELS.keys())),
    )
    parser.add_argument(
        "--model-path", default=None,
        help="自定义本地模型权重路径（可选，覆盖 --model 的默认权重位置）",
    )
    parser.add_argument(
        "--no-half", action="store_true",
        help="禁用 FP16 半精度（默认 CUDA 下开启）",
    )
    args = parser.parse_args()

    # 1) 选择设备（本地自动 CUDA / CPU）
    device, use_half = select_device(force_cpu=False)
    if args.no_half:
        use_half = False
        log.info("[设备] 已通过 --no-half 禁用半精度。")

    # 2) 准备模型权重（支持自定义路径；否则按 --model 在 weights 目录找/下载）
    weight_path = args.model_path or model_path(args.model)
    if not os.path.exists(weight_path):
        log.warning("[模型] 未找到权重文件：%s", weight_path)
        download_model(args.model)
    else:
        log.info("[模型] 使用本地权重文件：%s", weight_path)

    # 3) 构建并加载模型（加载一次，多张图片可复用）
    upsampler = load_upsampler(args.model, device, use_half, args.tile, weight_path=args.model_path)

    # 4) 根据是否指定 --input，走命令行模式或图形界面模式
    if args.input:
        output_path = process_one_image(args.input, upsampler, args.outscale, args.output)
        sys.exit(0 if output_path else 1)
    else:
        run_gui(upsampler, args.outscale)


if __name__ == "__main__":
    main()
