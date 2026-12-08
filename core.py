# -*- coding: utf-8 -*-
"""
Real-ESRGAN 超分辨率核心引擎
================================

供以下入口共用：
  - main.py  本地命令行 / 图形界面（tkinter 文件选择）工具
  - app.py   云端 Gradio 网页

颜色约定：本模块内部一律使用 OpenCV 的 BGR 通道顺序，与
RealESRGANer.enhance() 的约定保持一致。Gradio 端（app.py）负责
在 RGB <-> BGR 之间转换。
"""

import logging
import os
import sys
import urllib.request

import numpy as np

try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "[错误] 缺少 PyTorch：%s。请先执行 pip install -r requirements.txt" % exc
    )

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "[错误] 缺少 OpenCV：%s。请先执行 pip install -r requirements.txt" % exc
    )


# ---------------- 日志 ----------------
log = logging.getLogger("RealESRGAN")

# ---------------- 常量 ----------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(SCRIPT_DIR, "weights")

# ---------------- 模型注册表 ----------------
# 覆盖多个主题：二次元 / 插画 / 壁纸 / 古风山水画 / 泼墨写意 / 古典油画 / 真实照片。
# 每个模型都标注网络结构、缩放倍数与官方权重下载地址（官方源 + 国内镜像）。
_GITHUB_BASE = "https://github.com/xinntao/Real-ESRGAN/releases/download"
MODELS = {
    # 动漫 / 插画专用，v3 版（SRVGG 紧凑结构），二次元/壁纸/绘画首选
    "realesr-animevideov3": {
        "label": "动漫/插画 v3（二次元、壁纸、绘画）",
        "filename": "realesr-animevideov3.pth",
        "scale": 4,
        "arch": "srvgg",
        "num_feat": 64,
        "num_conv": 16,
        "url": f"{_GITHUB_BASE}/v0.2.5.0/realesr-animevideov3.pth",
    },
    # 动漫专用，6 个残差块，线条更锐
    "RealESRGAN_x4plus_anime_6B": {
        "label": "动漫 6B（二次元、线条更锐）",
        "filename": "RealESRGAN_x4plus_anime_6B.pth",
        "scale": 4,
        "arch": "rrdbnet",
        "num_block": 6,
        "url": f"{_GITHUB_BASE}/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    },
    # 通用 v3：真实照片、古风山水画、泼墨写意、古典油画等
    "realesr-general-x4v3": {
        "label": "通用 v3（照片、山水画、写意）",
        "filename": "realesr-general-x4v3.pth",
        "scale": 4,
        "arch": "srvgg",
        "num_feat": 64,
        "num_conv": 32,
        "url": f"{_GITHUB_BASE}/v0.2.5.0/realesr-general-x4v3.pth",
    },
    # 通用 x4plus：真实照片、人脸（原有默认模型）
    "RealESRGAN_x4plus": {
        "label": "通用 x4plus（照片、人脸）",
        "filename": "RealESRGAN_x4plus.pth",
        "scale": 4,
        "arch": "rrdbnet",
        "num_block": 23,
        "url": f"{_GITHUB_BASE}/v0.1.0/RealESRGAN_x4plus.pth",
    },
}

DEFAULT_MODEL_KEY = "realesr-animevideov3"

# 国内下载镜像前缀：先试官方 GitHub，失败再依次尝试这些加速前缀（前缀 + 完整 URL）
_MIRROR_PREFIXES = [
    "",
    "https://ghfast.top/",
    "https://gh-proxy.com/",
    "https://ghproxy.net/",
]


def model_path(model_key: str) -> str:
    """返回指定模型权重在本地的完整路径。"""
    return os.path.join(WEIGHTS_DIR, MODELS[model_key]["filename"])


def model_choices():
    """返回 [(显示名, key), ...] 列表，供 Gradio / CLI 使用。"""
    return [(info["label"], key) for key, info in MODELS.items()]


# ---------------- 工具函数 ----------------
def _download_report(block_num: int, block_size: int, total_size: int) -> None:
    """下载进度回调。"""
    done = block_num * block_size
    if total_size > 0:
        percent = done / total_size * 100.0
        done_mb = done / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        sys.stdout.write(
            "\r[下载] 进度：%.1f%%  (%.1f MB / %.1f MB)" % (percent, done_mb, total_mb)
        )
        sys.stdout.flush()


def download_model(model_key: str, dest_path: str = None) -> None:
    """
    下载指定模型的权重，带进度条。
    先尝试官方 GitHub 源，失败后依次尝试国内镜像前缀。
    """
    if model_key not in MODELS:
        raise KeyError("未知模型：%s" % model_key)
    dest_path = dest_path or model_path(model_key)
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    info = MODELS[model_key]
    log.info("[下载] 开始下载模型权重：%s（%s）", model_key, info["label"])
    log.info("[下载] 保存到：%s", dest_path)

    urls = [prefix + info["url"] for prefix in _MIRROR_PREFIXES]
    for i, url in enumerate(urls, 1):
        log.info("[下载] 尝试来源 %d/%d：%s", i, len(urls), url)
        try:
            # 若上一轮残留了不完整文件，先清掉再下
            if os.path.exists(dest_path):
                os.remove(dest_path)
            urllib.request.urlretrieve(url, dest_path, reporthook=_download_report)
            sys.stdout.write("\n")
            size = os.path.getsize(dest_path)
            # 权重最小也有 ~17MB；小于 1MB 基本是错误页/HTML，判为失败
            if size > 1024 * 1024:
                log.info("[下载] 模型权重下载完成（%.1f MB）。", size / (1024 * 1024))
                return
            log.warning("[下载] 文件异常（仅 %.1f KB），视为失败。", size / 1024)
        except Exception as exc:  # noqa: BLE001
            log.warning("[下载] 来源失败（%s），尝试下一个...", exc)

    log.error("[错误] 所有下载来源均失败。")
    log.error("[提示] 可手动下载 %s 放到 weights 目录，或换个网络环境重试。", info["filename"])
    sys.exit(1)


def _patch_torchvision_for_basicsr() -> None:
    """
    basicsr 内部使用了 torchvision>=0.15 已删除的
    torchvision.transforms.functional_tensor 模块（rgb_to_grayscale）。
    这里做一个兼容垫片，避免新版本 torchvision 下导入失败。
    """
    import types

    try:
        # 旧版本 torchvision 自带该模块，无需补丁
        import torchvision.transforms.functional_tensor  # noqa: F401
        return
    except ImportError:
        pass

    try:
        import torchvision.transforms.functional as _TF
        import torchvision.transforms as _T

        _ft = types.ModuleType("torchvision.transforms.functional_tensor")
        if hasattr(_TF, "rgb_to_grayscale"):
            _ft.rgb_to_grayscale = _TF.rgb_to_grayscale
        sys.modules["torchvision.transforms.functional_tensor"] = _ft
        _T.functional_tensor = _ft
        log.info("[兼容] 已为 basicsr 打上 torchvision functional_tensor 兼容补丁。")
    except Exception as exc:  # noqa: BLE001
        log.warning("[兼容] 补丁安装失败（%s），若后续导入报错请降低 torchvision 版本。", exc)


def select_device(force_cpu: bool = False):
    """
    选择计算设备，返回 (device, use_half)。

    force_cpu=True 时强制使用 CPU（云端无显卡），并打印清晰的慢速提示。
    """
    if not force_cpu and torch.cuda.is_available():
        device = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        log.info("[设备] 检测到 CUDA，使用 GPU：%s（显存 %.1f GB）", name, total_gb)
        use_half = True  # FP16 半精度，显存占用减半
    else:
        device = torch.device("cpu")
        use_half = False
        if force_cpu:
            log.info("[设备] 已按部署要求强制使用 CPU（云端无显卡）。")
            log.info("[提示] 云端处理较慢，请耐心等待。")
        else:
            log.warning("[设备] 未检测到可用 CUDA，已回退到 CPU（处理速度会较慢）。")
    return device, use_half


def load_upsampler(model_key: str, device, use_half: bool, tile: int, weight_path: str = None):
    """
    按模型名构建并加载对应的 Real-ESRGAN 模型，返回可复用的 upsampler。
    weight_path 可覆盖默认权重路径（例如用户指定的本地文件）。
    """
    if model_key not in MODELS:
        raise KeyError("未知模型：%s" % model_key)
    info = MODELS[model_key]
    scale = info["scale"]
    log.info("[模型] 正在加载 Real-ESRGAN 模型：%s（%s）...", model_key, info["label"])

    # 兼容补丁需在导入 basicsr/realesrgan 之前调用
    _patch_torchvision_for_basicsr()

    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan.archs.srvgg_arch import SRVGGNetCompact
    from realesrgan import RealESRGANer

    # 按注册表里的网络结构参数构建模型
    if info["arch"] == "srvgg":
        model = SRVGGNetCompact(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=info["num_feat"],
            num_conv=info["num_conv"],
            upscale=scale,
            act_type="prelu",
        )
    else:  # rrdbnet
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=info["num_block"],
            num_grow_ch=32,
            scale=scale,
        )

    # tile 切块处理，防止显存 / 内存爆炸
    upsampler_kwargs = dict(
        scale=scale,
        model_path=weight_path or model_path(model_key),
        model=model,
        tile=tile,
        tile_pad=10,
        pre_pad=10,
        half=use_half,
    )
    try:
        upsampler = RealESRGANer(device=device, **upsampler_kwargs)
    except TypeError:
        # 兼容旧版 realesrgan（使用 gpu_id 而非 device）
        gpu_id = 0 if device.type == "cuda" else None
        upsampler = RealESRGANer(gpu_id=gpu_id, **upsampler_kwargs)

    log.info(
        "[模型] 模型加载完毕。（device=%s, half=%s, tile=%d, tile_pad=10）",
        device, use_half, tile,
    )
    return upsampler


# 进程内缓存：同一个模型只加载一次，切换模型时按需加载并复用
_upsampler_cache = {}


def get_upsampler(model_key: str, device, use_half: bool, tile: int):
    """获取（或按需加载并缓存）指定模型的 upsampler。"""
    if model_key not in _upsampler_cache:
        _upsampler_cache[model_key] = load_upsampler(model_key, device, use_half, tile)
    return _upsampler_cache[model_key]


# ---------------- 锐化参数 ----------------
SHARPEN_ENABLED = True          # 是否对超分结果做轻微锐化
SHARPEN_METHOD = "unsharp"      # "unsharp"（非锐化掩蔽）或 "laplacian"（拉普拉斯算子）
SHARPEN_AMOUNT = 0.6            # 锐化强度：越大越锐利，建议 0.3~0.8
SHARPEN_SIGMA = 1.0             # unsharp 方法的高斯模糊 sigma


def sharpen_image(img, amount=None):
    """
    对图像的高频边缘做轻微锐化增强。

    支持两种方法（由 SHARPEN_METHOD 控制）：
      - "unsharp"   非锐化掩蔽（Unsharp Masking）：原图 + amount*(原图 - 高斯模糊)
      - "laplacian" 拉普拉斯算子：原图 + amount*Laplacian(原图)

    amount：锐化强度，None 时使用模块常量 SHARPEN_AMOUNT。
    仅对 RGB/BGR 通道锐化，若含 alpha 通道则保持不变。
    """
    if img is None:
        return img

    # 超分输出通常为 uint8；若为其它类型先归一化到 uint8
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    # 拆分 alpha 通道（若有），避免锐化透明度
    if img.ndim == 3 and img.shape[2] == 4:
        bgr, alpha = img[:, :, :3], img[:, :, 3:]
    else:
        bgr, alpha = img, None

    amount = float(SHARPEN_AMOUNT if amount is None else amount)
    if SHARPEN_METHOD == "laplacian":
        # 拉普拉斯算子提取高频边缘，叠加回原图
        laplacian = cv2.Laplacian(bgr, cv2.CV_64F)
        sharpened = cv2.addWeighted(bgr.astype(np.float64), 1.0, laplacian, amount, 0.0)
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
    else:
        # 非锐化掩蔽：清晰图 = 原图 + amount*(原图 - 高斯模糊)
        blurred = cv2.GaussianBlur(bgr, (0, 0), SHARPEN_SIGMA)
        sharpened = cv2.addWeighted(bgr, 1.0 + amount, blurred, -amount, 0.0)

    if alpha is not None:
        return np.concatenate([sharpened, alpha], axis=2)
    return sharpened


def enhance_image(img, upsampler, outscale: float, sharpen_amount=None):
    """
    对一张 BGR 图像执行超分，返回增强后的 BGR 图像。
    img 为 numpy 数组（BGR），outscale 为目标放大倍数。
    sharpen_amount 为边缘锐化强度（None 时使用默认值 SHARPEN_AMOUNT）。
    """
    output, _ = upsampler.enhance(img, outscale=outscale)
    if SHARPEN_ENABLED:
        output = sharpen_image(output, amount=sharpen_amount)
    return output


def imread_unicode(path: str):
    """读取图片，兼容 Windows 下 opencv 无法处理非 ASCII（中文）路径的问题。"""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is not None:
        return img
    # cv2.imread 对中文路径会静默返回 None，改用 imdecode 兜底
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)


def imwrite_unicode(path: str, img) -> bool:
    """保存图片，兼容 Windows 下非 ASCII（中文）路径。"""
    if cv2.imwrite(path, img):
        return True
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(path)
    return True
