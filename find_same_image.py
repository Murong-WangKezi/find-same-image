#!/usr/bin/env python3
"""
在指定目录及子目录的 .jpg / .jpeg 文件中，查找与目标图像内容一模一样的图片（支持不同尺寸/压缩质量）。

工作原理（三级过滤，兼顾速度与准确率）：
1. 快速通道：文件大小与 SHA-256 哈希完全一致时直接判定为 100% 相同。
2. 宽高比预筛 + 64位差值感知哈希（dHash）粗筛：快速剔除不同构图与比例的图片。
3. 统一尺寸 RGB 像素级精确比对（MAE + RMSE）：验证缩放后像素高度一致，避免相似图误报。

依赖说明：
- 推荐安装 Pillow（`pip3 install Pillow`）以获得跨平台支持与最佳扫描速度。
- 在 macOS 上未安装 Pillow 时，会自动降级使用系统内置的 `sips` 命令（零依赖可直接运行）。
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

try:
    from PIL import Image, ImageOps

    HAS_PIL = True
    RESAMPLE_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS
except ImportError:
    HAS_PIL = False
    RESAMPLE_LANCZOS = None

HAS_SIPS = sys.platform == "darwin" and shutil.which("sips") is not None

JPEG_EXTENSIONS = {".jpg", ".jpeg"}


@dataclass(frozen=True)
class ImageSignature:
    """用于比对的图像特征指纹。"""

    path: Path
    width: int
    height: int
    dhash: int
    rgb_pixels: bytes  # 长度为 compare_size * compare_size * 3 的 RGB 字节序列
    file_size: int


@dataclass(frozen=True)
class MatchResult:
    """单张图片的匹配结果。"""

    path: Path
    width: int
    height: int
    dhash_distance: int
    mae: float
    rmse: float
    exact_file: bool = False

    @property
    def similarity(self) -> float:
        """基于 MAE 计算的直观相似度百分比（0 ~ 100%）。"""
        return max(0.0, (1.0 - self.mae / 255.0) * 100.0)


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def hamming_distance(h1: int, h2: int) -> int:
    # 兼容 Python 3.9（int.bit_count 在 3.10 引入）
    return bin(h1 ^ h2).count("1")


def compute_dhash_from_rgb(rgb: bytes, width: int, height: int) -> int:
    """
    从固定尺寸的 RGB 像素计算 64-bit 差值哈希（dHash，9x8 网格）。
    使用最近邻/区域均值下采样到 9x8 灰度图，比较每行相邻像素亮度大小。
    """
    grid_w, grid_h = 9, 8
    gray = [0.0] * (grid_w * grid_h)

    for gy in range(grid_h):
        y0 = (gy * height) // grid_h
        y1 = max(y0 + 1, ((gy + 1) * height) // grid_h)
        for gx in range(grid_w):
            x0 = (gx * width) // grid_w
            x1 = max(x0 + 1, ((gx + 1) * width) // grid_w)
            acc = 0.0
            count = 0
            for y in range(y0, y1):
                row_offset = y * width * 3
                for x in range(x0, x1):
                    idx = row_offset + x * 3
                    # Rec. 601 亮度公式
                    acc += (
                        0.299 * rgb[idx]
                        + 0.587 * rgb[idx + 1]
                        + 0.114 * rgb[idx + 2]
                    )
                    count += 1
            gray[gy * grid_w + gx] = acc / count

    bits = 0
    for gy in range(grid_h):
        row = gy * grid_w
        for gx in range(grid_w - 1):
            bits = (bits << 1) | (1 if gray[row + gx] > gray[row + gx + 1] else 0)
    return bits


def _parse_bmp_rgb(bmp_path: Path) -> Tuple[int, int, bytes]:
    """解析 sips 输出的 24-bit 或 32-bit 未压缩 BMP 文件，返回 (width, height, rgb_bytes)。"""
    data = bmp_path.read_bytes()
    if len(data) < 54 or data[:2] != b"BM":
        raise ValueError(f"无效的 BMP 文件: {bmp_path}")

    pixel_offset = struct.unpack_from("<I", data, 10)[0]
    width, raw_height = struct.unpack_from("<ii", data, 18)
    bpp = struct.unpack_from("<H", data, 28)[0]
    compression = struct.unpack_from("<I", data, 30)[0]

    if width <= 0 or raw_height == 0:
        raise ValueError(f"异常的 BMP 尺寸: {width}x{raw_height}")
    if bpp not in (24, 32):
        raise ValueError(f"不支持的 BMP 位深: {bpp}")
    if compression not in (0, 3):  # BI_RGB 或 BI_BITFIELDS
        raise ValueError(f"不支持的 BMP 压缩方式: {compression}")

    height = abs(raw_height)
    top_down = raw_height < 0
    bytes_per_pixel = bpp // 8
    row_stride = ((width * bytes_per_pixel + 3) // 4) * 4

    # 处理 32-bit BI_BITFIELDS 通道掩码（默认为 BGRA）
    r_idx, g_idx, b_idx = 2, 1, 0
    if bpp == 32 and compression == 3 and len(data) >= 66:
        r_mask, g_mask, b_mask = struct.unpack_from("<III", data, 54)
        mask_to_byte = {
            0x000000FF: 0,
            0x0000FF00: 1,
            0x00FF0000: 2,
            0xFF000000: 3,
        }
        if r_mask in mask_to_byte and g_mask in mask_to_byte and b_mask in mask_to_byte:
            r_idx = mask_to_byte[r_mask]
            g_idx = mask_to_byte[g_mask]
            b_idx = mask_to_byte[b_mask]

    out = bytearray(width * height * 3)
    dst_pos = 0
    for y in range(height):
        src_y = y if top_down else (height - 1 - y)
        row_start = pixel_offset + src_y * row_stride
        for x in range(width):
            p = row_start + x * bytes_per_pixel
            out[dst_pos] = data[p + r_idx]
            out[dst_pos + 1] = data[p + g_idx]
            out[dst_pos + 2] = data[p + b_idx]
            dst_pos += 3

    return width, height, bytes(out)


def _get_dimensions_sips(path: Path) -> Tuple[int, int]:
    """通过 macOS sips 读取图片原始像素宽高（已考虑方向信息）。"""
    proc = subprocess.run(
        ["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    width = height = 0
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("pixelWidth:"):
            val = line.split(":", 1)[1].strip()
            if val.isdigit():
                width = int(val)
        elif line.startswith("pixelHeight:"):
            val = line.split(":", 1)[1].strip()
            if val.isdigit():
                height = int(val)
    if width <= 0 or height <= 0:
        raise ValueError(f"无法读取图片尺寸（文件可能已损坏或非有效图片）: {path}")
    return width, height


def _load_signature_sips(
    path: Path,
    compare_size: int,
    expected_aspect: Optional[float] = None,
    aspect_tolerance: float = 0.03,
) -> Optional[ImageSignature]:
    width, height = _get_dimensions_sips(path)
    if expected_aspect is not None and not _aspect_matches(
        width, height, expected_aspect, aspect_tolerance
    ):
        return None

    fd, tmp_name = tempfile.mkstemp(suffix=".bmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        subprocess.run(
            [
                "sips",
                "-z",
                str(compare_size),
                str(compare_size),
                "-s",
                "format",
                "bmp",
                str(path),
                "--out",
                str(tmp_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=True,
        )
        w, h, rgb = _parse_bmp_rgb(tmp_path)
        if w != compare_size or h != compare_size:
            raise ValueError(f"缩放尺寸不符: 期望 {compare_size}x{compare_size}, 实际 {w}x{h}")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    dhash = compute_dhash_from_rgb(rgb, compare_size, compare_size)
    return ImageSignature(
        path=path,
        width=width,
        height=height,
        dhash=dhash,
        rgb_pixels=rgb,
        file_size=path.stat().st_size,
    )


def _compute_dhash_pil(img: "Image.Image") -> int:
    """从 Pillow 图像计算 64-bit 差值哈希（9x8 灰度）。"""
    gray_small = img.convert("L").resize((9, 8), RESAMPLE_LANCZOS)
    gray_pixels = list(gray_small.getdata())
    dhash = 0
    for row in range(8):
        row_start = row * 9
        for col in range(8):
            dhash = (dhash << 1) | (
                1 if gray_pixels[row_start + col] > gray_pixels[row_start + col + 1] else 0
            )
    return dhash


def _load_signature_pil(
    path: Path,
    compare_size: int,
    expected_aspect: Optional[float] = None,
    aspect_tolerance: float = 0.03,
) -> Optional[ImageSignature]:
    with Image.open(path) as img:
        width, height = img.size
        # 先仅读取 EXIF Orientation 头做宽高比预筛，避免解码不匹配图片的像素
        orientation = img.getexif().get(0x0112, 1)
        if orientation in (5, 6, 7, 8):
            width, height = height, width

        if width <= 0 or height <= 0:
            raise ValueError(f"无效的图片尺寸: {width}x{height}")

        if expected_aspect is not None and not _aspect_matches(
            width, height, expected_aspect, aspect_tolerance
        ):
            return None

        img = ImageOps.exif_transpose(img)
        width, height = img.size
        rgb_img = img.convert("RGB")
        dhash = _compute_dhash_pil(rgb_img)
        resized = rgb_img.resize((compare_size, compare_size), RESAMPLE_LANCZOS)
        rgb_bytes = resized.tobytes()

    return ImageSignature(
        path=path,
        width=width,
        height=height,
        dhash=dhash,
        rgb_pixels=rgb_bytes,
        file_size=path.stat().st_size,
    )


def _match_candidate_pil(
    path: Path,
    target_sig: ImageSignature,
    *,
    compare_size: int,
    expected_aspect: Optional[float],
    aspect_tolerance: float,
    dhash_threshold: int,
    mae_threshold: float,
    rmse_threshold: float,
) -> Optional[MatchResult]:
    """
    针对海量 JPEG 照片优化的 Pillow 候选比对路径：
    1. 仅读文件头做宽高比预筛（不解码像素）；
    2. 利用 JPEG draft() 在 DCT 解码阶段降采样（速度提升 5~10 倍）；
    3. 先做 dHash 粗筛，未通过则直接退出，跳过 64x64 缩放与像素逐点比对。
    """
    with Image.open(path) as img:
        orig_width, orig_height = img.size
        orientation = img.getexif().get(0x0112, 1)
        if orientation in (5, 6, 7, 8):
            orig_width, orig_height = orig_height, orig_width

        if orig_width <= 0 or orig_height <= 0:
            raise ValueError(f"无效的图片尺寸: {orig_width}x{orig_height}")

        if expected_aspect is not None and not _aspect_matches(
            orig_width, orig_height, expected_aspect, aspect_tolerance
        ):
            return None

        # JPEG DCT 阶段直接降采样解码（保留足够分辨率供 LANCZOS 下采样，几乎无精度损失）
        draft_dim = max(128, compare_size * 2)
        img.draft("RGB", (draft_dim, draft_dim))
        img = ImageOps.exif_transpose(img)

        # 阶段 2：dHash 粗筛（无需先做 compare_size 缩放）
        dhash = _compute_dhash_pil(img)
        dist = hamming_distance(target_sig.dhash, dhash)
        if dist > dhash_threshold:
            return None

        # 阶段 3：仅对通过 dHash 的极少数候选图做 RGB 像素级精确比对
        rgb_bytes = img.convert("RGB").resize((compare_size, compare_size), RESAMPLE_LANCZOS).tobytes()
        mae, rmse = compare_rgb_pixels(target_sig.rgb_pixels, rgb_bytes)
        if mae <= mae_threshold and rmse <= rmse_threshold:
            return MatchResult(
                path=path,
                width=orig_width,
                height=orig_height,
                dhash_distance=dist,
                mae=mae,
                rmse=rmse,
                exact_file=False,
            )
    return None


def _aspect_matches(
    width: int, height: int, target_aspect: float, tolerance: float
) -> bool:
    aspect = width / height
    rel_diff = abs(aspect - target_aspect) / max(aspect, target_aspect)
    return rel_diff <= tolerance


def load_image_signature(
    path: Path,
    compare_size: int,
    expected_aspect: Optional[float] = None,
    aspect_tolerance: float = 0.03,
) -> Optional[ImageSignature]:
    if HAS_PIL:
        return _load_signature_pil(path, compare_size, expected_aspect, aspect_tolerance)
    if HAS_SIPS:
        return _load_signature_sips(path, compare_size, expected_aspect, aspect_tolerance)
    raise RuntimeError(
        "未检测到 Pillow 库。请先安装依赖：pip3 install Pillow"
    )


def compare_rgb_pixels(rgb1: bytes, rgb2: bytes) -> Tuple[float, float]:
    """计算两组等长 RGB 字节序列的 MAE（平均绝对误差）和 RMSE（均方根误差）。"""
    total_abs = 0
    total_sq = 0
    for a, b in zip(rgb1, rgb2):
        diff = a - b
        total_abs += abs(diff)
        total_sq += diff * diff
    n = len(rgb1)
    mae = total_abs / n
    rmse = math.sqrt(total_sq / n)
    return mae, rmse


def iter_jpeg_files(search_dir: Path) -> Iterable[Path]:
    """递归遍历目录及所有子目录中的 .jpg / .jpeg 文件（不区分大小写）。"""
    for root, _, files in os.walk(search_dir):
        root_path = Path(root)
        for name in files:
            # 忽略 macOS AppleDouble 元数据文件（如 ._IMG_001.jpg）
            if name.startswith("._"):
                continue
            if Path(name).suffix.lower() in JPEG_EXTENSIONS:
                yield root_path / name


def format_match(match: MatchResult, verbose: bool = False) -> str:
    """格式化单条匹配结果输出。"""
    resolved = match.path.resolve()
    if not verbose:
        return str(resolved)
    tag = "完全一致(SHA256)" if match.exact_file else f"相似度 {match.similarity:.2f}%"
    return (
        f"{resolved}  "
        f"[{tag} | {match.width}x{match.height} | "
        f"MAE={match.mae:.2f} | RMSE={match.rmse:.2f} | dHash={match.dhash_distance}]"
    )


def find_matching_images(
    target_image: Path,
    search_dir: Path,
    *,
    compare_size: int = 64,
    dhash_threshold: int = 10,
    mae_threshold: float = 8.0,
    rmse_threshold: Optional[float] = None,
    aspect_tolerance: float = 0.03,
    ignore_aspect_ratio: bool = False,
    exclude_self: bool = False,
    workers: Optional[int] = None,
    verbose: bool = False,
    show_progress: bool = False,
    on_match: Optional[Callable[[MatchResult], None]] = None,
    max_matches: Optional[int] = None,
) -> Tuple[List[MatchResult], int, int]:
    """
    在 search_dir 中查找与 target_image 一模一样的 .jpg/.jpeg 图片。

    - on_match: 每找到一张匹配图片立即触发的回调（可用于实时输出结果）。
    - max_matches: 找到指定数量的匹配后提前终止扫描（None 表示扫描全部）。

    返回：(匹配结果列表, 实际扫描的文件数, 解码失败的文件数)
    """
    if not target_image.is_file():
        raise FileNotFoundError(f"目标图片不存在: {target_image}")
    if not search_dir.is_dir():
        raise NotADirectoryError(f"搜索目录不存在: {search_dir}")

    if rmse_threshold is None:
        rmse_threshold = mae_threshold * 1.8

    target_resolved = target_image.resolve()
    target_sig = load_image_signature(target_image, compare_size=compare_size)
    assert target_sig is not None
    target_aspect = None if ignore_aspect_ratio else (target_sig.width / target_sig.height)
    target_sha256 = sha256_file(target_image)

    candidates = list(iter_jpeg_files(search_dir))
    if exclude_self:
        candidates = [p for p in candidates if p.resolve() != target_resolved]

    total = len(candidates)
    if total == 0:
        return [], 0, 0

    def check_one(path: Path) -> Tuple[Optional[MatchResult], Optional[str]]:
        try:
            stat = path.stat()
            # 快速通道：文件大小相同则直接比对 SHA-256
            if stat.st_size == target_sig.file_size:
                if sha256_file(path) == target_sha256:
                    return (
                        MatchResult(
                            path=path,
                            width=target_sig.width,
                            height=target_sig.height,
                            dhash_distance=0,
                            mae=0.0,
                            rmse=0.0,
                            exact_file=True,
                        ),
                        None,
                    )

            if HAS_PIL:
                match = _match_candidate_pil(
                    path,
                    target_sig,
                    compare_size=compare_size,
                    expected_aspect=target_aspect,
                    aspect_tolerance=aspect_tolerance,
                    dhash_threshold=dhash_threshold,
                    mae_threshold=mae_threshold,
                    rmse_threshold=rmse_threshold,
                )
                return match, None

            sig = load_image_signature(
                path,
                compare_size=compare_size,
                expected_aspect=target_aspect,
                aspect_tolerance=aspect_tolerance,
            )
            if sig is None:
                return None, None

            dist = hamming_distance(target_sig.dhash, sig.dhash)
            if dist > dhash_threshold:
                return None, None

            mae, rmse = compare_rgb_pixels(target_sig.rgb_pixels, sig.rgb_pixels)
            if mae <= mae_threshold and rmse <= rmse_threshold:
                return (
                    MatchResult(
                        path=path,
                        width=sig.width,
                        height=sig.height,
                        dhash_distance=dist,
                        mae=mae,
                        rmse=rmse,
                        exact_file=False,
                    ),
                    None,
                )
            return None, None
        except Exception as exc:
            return None, f"{path}: {exc}"

    cpu_cnt = os.cpu_count() or 4
    max_workers = workers or max(1, min(16, cpu_cnt * 2 if HAS_PIL else cpu_cnt))
    max_pending = max_workers * 8
    matches: List[MatchResult] = []
    errors = 0
    done_count = 0
    start_time = time.monotonic()
    last_report = 0.0
    stopped_early = False

    def clear_progress_line() -> None:
        nonlocal last_report
        if show_progress:
            print("\r\x1b[K", end="", file=sys.stderr, flush=True)
            last_report = 0.0

    def report_progress(force: bool = False) -> None:
        nonlocal last_report
        if not show_progress:
            return
        now = time.monotonic()
        if not force and (now - last_report) < 0.2:
            return
        last_report = now
        elapsed = max(now - start_time, 1e-6)
        speed = done_count / elapsed
        eta = (total - done_count) / speed if speed > 0 else 0.0
        pct = done_count * 100.0 / total
        end_char = "\n" if force else ""
        print(
            f"\r[进度] {done_count}/{total} ({pct:5.1f}%) | "
            f"{speed:6.0f} 张/秒 | 匹配: {len(matches)} | 剩余约 {eta:4.1f}s   ",
            end=end_char,
            file=sys.stderr,
            flush=True,
        )

    candidate_iter = iter(candidates)
    executor = ThreadPoolExecutor(max_workers=max_workers)
    try:
        pending = set()
        for _ in range(min(max_pending, total)):
            pending.add(executor.submit(check_one, next(candidate_iter)))

        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                done_count += 1
                match, err = fut.result()
                if err is not None:
                    errors += 1
                    if verbose:
                        clear_progress_line()
                        print(f"[警告] 跳过无法读取的文件: {err}", file=sys.stderr, flush=True)
                elif match is not None:
                    matches.append(match)
                    if on_match is not None:
                        clear_progress_line()
                        on_match(match)
                    if max_matches is not None and len(matches) >= max_matches:
                        stopped_early = True
                        break

                nxt = next(candidate_iter, None)
                if nxt is not None:
                    pending.add(executor.submit(check_one, nxt))

            if stopped_early:
                for fut in pending:
                    fut.cancel()
                break

            report_progress(force=False)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    report_progress(force=True)

    # 按 MAE 从小到大排序（越一致越靠前）
    matches.sort(key=lambda m: (m.mae, m.dhash_distance, str(m.path)))
    return matches, done_count, errors


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="遍历目录和子目录中的 .jpg / .jpeg 文件，寻找与目标照片一模一样的图片路径（支持不同尺寸）。"
    )
    parser.add_argument("target_image", type=Path, help="目标照片路径")
    parser.add_argument("search_dir", type=Path, help="要搜索的根目录路径")
    parser.add_argument(
        "--mae-threshold",
        type=float,
        default=8.0,
        help="像素平均绝对误差阈值（0~255，越小越严格，默认 8.0）",
    )
    parser.add_argument(
        "--dhash-threshold",
        type=int,
        default=10,
        help="64位感知哈希（dHash）汉明距离阈值（默认 10）",
    )
    parser.add_argument(
        "--aspect-tolerance",
        type=float,
        default=0.03,
        help="宽高比允许的相对误差（默认 0.03，即 3%%）",
    )
    parser.add_argument(
        "--ignore-aspect-ratio",
        action="store_true",
        help="忽略宽高比差异（可用于查找被拉伸变形的同一张图）",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=64,
        help="像素精确比对时的统一缩放边长（默认 64，即 64x64）",
    )
    parser.add_argument(
        "--exclude-self",
        action="store_true",
        help="排除目标照片自身路径（当目标照片位于搜索目录内时）",
    )
    parser.add_argument(
        "--first",
        action="store_true",
        help="找到第 1 张匹配图片后立即停止扫描（等同 --max-matches 1）",
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=None,
        help="最多找到 N 张匹配图片后提前停止扫描",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="并发扫描线程数（默认自动根据 CPU 核数设置）",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="关闭终端扫描进度显示",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="显示详细信息（相似度、分辨率、MAE、扫描统计等）",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if not HAS_PIL:
        if HAS_SIPS:
            if args.verbose:
                print(
                    "[提示] 未安装 Pillow，已自动使用 macOS 内置 sips 引擎。"
                    "如需更快处理大量图片，可运行: pip3 install Pillow",
                    file=sys.stderr,
                )
        else:
            print("错误：未安装 Pillow，请先运行: pip3 install Pillow", file=sys.stderr)
            return 2

    max_matches = 1 if args.first else args.max_matches
    if max_matches is not None and max_matches <= 0:
        print("错误：--max-matches 必须为正整数", file=sys.stderr)
        return 2

    show_progress = (not args.no_progress) and sys.stderr.isatty()
    start_ts = time.monotonic()

    def print_match_immediately(match: MatchResult) -> None:
        print(format_match(match, verbose=args.verbose), flush=True)

    try:
        matches, total_scanned, errors = find_matching_images(
            target_image=args.target_image,
            search_dir=args.search_dir,
            compare_size=args.size,
            dhash_threshold=args.dhash_threshold,
            mae_threshold=args.mae_threshold,
            aspect_tolerance=args.aspect_tolerance,
            ignore_aspect_ratio=args.ignore_aspect_ratio,
            exclude_self=args.exclude_self,
            workers=args.workers,
            verbose=args.verbose,
            show_progress=show_progress,
            on_match=print_match_immediately,
            max_matches=max_matches,
        )
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1

    elapsed = time.monotonic() - start_ts
    if args.verbose:
        engine = "Pillow" if HAS_PIL else "sips"
        stop_note = "（已达到匹配上限提前停止）" if max_matches and len(matches) >= max_matches else ""
        print(
            f"扫描完成{stop_note}（引擎: {engine}，耗时 {elapsed:.2f}s）：共检查 {total_scanned} 个 .jpg/.jpeg 文件"
            f"（跳过错误 {errors} 个），共找到 {len(matches)} 个匹配结果。",
            file=sys.stderr,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
