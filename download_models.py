# -*- coding: utf-8 -*-
"""从魔搭 ModelScope 下载 SD 放大所需的模型到 D 盘。"""
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("model_dl")

from modelscope import snapshot_download

log.info("=== 下载 SD 1.5（diffusers 格式，约 4.2GB）===")
snapshot_download(
    "AI-ModelScope/stable-diffusion-v1-5",
    local_dir=r"D:\sd_models\stable-diffusion-v1-5",
    allow_patterns=["*.safetensors", "*.json", "*.txt"],
    ignore_patterns=["*.ckpt", "*.bin", "*.yaml", "v1-5-pruned*", "safety_checker/*.safetensors"],
    max_workers=4,
)
log.info("=== SD 1.5 下载完成 ===")

log.info("=== 下载 ControlNet Tile（diffusers 格式，约 1.45GB）===")
snapshot_download(
    "camenduru/control_v11f1e_sd15_tile",
    local_dir=r"D:\sd_models\control_v11f1e_sd15_tile",
    allow_patterns=["config.json", "diffusion_pytorch_model.bin"],
    max_workers=4,
)
log.info("=== ControlNet Tile 下载完成 ===")
log.info("ALL_DOWNLOADS_DONE")
