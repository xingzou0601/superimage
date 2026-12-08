# weights/ — 模型权重目录

本目录用于存放 **Real-ESRGAN** 的模型权重（`.pth` 文件）。

> ⚠️ 权重文件体积较大，已通过 `.gitignore` 忽略，**不会**被提交到仓库。
> 首次运行程序时，若缺少对应权重，会自动从 GitHub 官方源（并依次回退到国内镜像）下载到本目录。

## 需要放入的文件

| 模型 key | 文件名 | 用途 | 下载地址 |
| --- | --- | --- | --- |
| `realesr-animevideov3`（默认） | `realesr-animevideov3.pth` | 动漫 / 插画 / 壁纸 / 绘画 | [下载](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth) |
| `RealESRGAN_x4plus_anime_6B` | `RealESRGAN_x4plus_anime_6B.pth` | 动漫专用，线条更锐 | [下载](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth) |
| `realesr-general-x4v3` | `realesr-general-x4v3.pth` | 通用 v3（照片、山水画、写意） | [下载](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth) |
| `RealESRGAN_x4plus` | `RealESRGAN_x4plus.pth` | 通用 x4plus（照片、人脸） | [下载](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth) |

## 手动下载方法

把对应 `.pth` 文件下载后，直接放到本目录（即 `weights/`）下即可，程序会自动识别。

> 💡 国内网络下载失败时，程序内置了 `ghfast.top` / `gh-proxy.com` / `ghproxy.net` 镜像回退，一般无需手动处理。
