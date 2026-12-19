#!/usr/bin/env python3
"""Document photos -> clean scans, with identity photos and coloured marks kept.

The script is deliberately driven by one JSON object on stdin so the DSH host
plugin can batch many files without invoking Python once per image.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import sys
import traceback
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, UnidentifiedImageError


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


INPUT_SUFFIX_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".jfif": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}
FORMAT_EXTENSIONS = {"jpeg": ".jpg", "png": ".png", "webp": ".webp"}
SUPPORTED_FORMATS = {"same", "jpeg", "png", "webp"}
DPI = (300, 300)


class ScanError(Exception):
    """A problem the user can fix."""


class ToolOutputError(Exception):
    """The job shape sent by the calling plugin is invalid."""


def load_rgb(path: Path) -> Image.Image:
    im = Image.open(path)
    try:
        im.seek(0)
    except Exception:
        pass
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    if im.mode == "RGB":
        return im
    if im.mode in ("I;16", "I;16L", "I;16B", "I"):
        data = np.asarray(im, dtype=np.float32)
        top = float(data.max()) if data.size else 0.0
        if top > 255.0:
            data = data * (255.0 / top)
        im = Image.fromarray(np.clip(data, 0, 255).astype(np.uint8), "L")
    elif im.mode == "F":
        data = np.asarray(im, dtype=np.float32)
        top = float(data.max()) if data.size else 0.0
        if top > 1.0:
            data = data * (255.0 / top)
        else:
            data = data * 255.0
        im = Image.fromarray(np.clip(data, 0, 255).astype(np.uint8), "L")
    return im.convert("RGB")


def otsu(gray: np.ndarray) -> int:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    sum_all = float(np.dot(np.arange(256), hist))
    sum_b = 0.0
    w_b = 0.0
    best_t = 128
    best_v = -1.0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_v:
            best_v = var
            best_t = t
    return best_t


def label_mask(mask: np.ndarray):
    """4-connected components for a (deliberately small) bool array."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    current = 0
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or labels[y, x]:
                continue
            current += 1
            labels[y, x] = current
            queue = deque([(y, x)])
            while queue:
                cy, cx = queue.popleft()
                if cy > 0 and mask[cy - 1, cx] and not labels[cy - 1, cx]:
                    labels[cy - 1, cx] = current
                    queue.append((cy - 1, cx))
                if cy + 1 < h and mask[cy + 1, cx] and not labels[cy + 1, cx]:
                    labels[cy + 1, cx] = current
                    queue.append((cy + 1, cx))
                if cx > 0 and mask[cy, cx - 1] and not labels[cy, cx - 1]:
                    labels[cy, cx - 1] = current
                    queue.append((cy, cx - 1))
                if cx + 1 < w and mask[cy, cx + 1] and not labels[cy, cx + 1]:
                    labels[cy, cx + 1] = current
                    queue.append((cy, cx + 1))
    return labels, current


def detect_page_mask(im: Image.Image):
    """Find the bright sheet, filling ink/photo holes, and whiten outside it.

    Returns (mask, coverage). A low coverage is treated as "no clear sheet" so
    ordinary photos never lose most of their contents to page segmentation.
    """
    w, h = im.size
    ds = max(2, math.ceil(max(w, h) / 900))
    sw, sh = max(1, w // ds), max(1, h // ds)
    small = im.resize((sw, sh), Image.LANCZOS)
    arr = np.asarray(small.convert("L"))
    threshold = max(80, int(round(otsu(arr) * 0.72)))
    rgb = np.asarray(small, dtype=np.int16)
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    bright = (arr > threshold) & (chroma < 95)
    dark = ~bright

    outside = np.zeros_like(dark, dtype=bool)
    queue: deque[tuple[int, int]] = deque()
    for x in range(sw):
        if dark[0, x] and not outside[0, x]:
            outside[0, x] = True
            queue.append((0, x))
        if dark[sh - 1, x] and not outside[sh - 1, x]:
            outside[sh - 1, x] = True
            queue.append((sh - 1, x))
    for y in range(sh):
        if dark[y, 0] and not outside[y, 0]:
            outside[y, 0] = True
            queue.append((y, 0))
        if dark[y, sw - 1] and not outside[y, sw - 1]:
            outside[y, sw - 1] = True
            queue.append((y, sw - 1))
    while queue:
        y, x = queue.popleft()
        if y > 0 and dark[y - 1, x] and not outside[y - 1, x]:
            outside[y - 1, x] = True
            queue.append((y - 1, x))
        if y + 1 < sh and dark[y + 1, x] and not outside[y + 1, x]:
            outside[y + 1, x] = True
            queue.append((y + 1, x))
        if x > 0 and dark[y, x - 1] and not outside[y, x - 1]:
            outside[y, x - 1] = True
            queue.append((y, x - 1))
        if x + 1 < sw and dark[y, x + 1] and not outside[y, x + 1]:
            outside[y, x + 1] = True
            queue.append((y, x + 1))

    page = ~outside
    labels, count = label_mask(page)
    if count == 0:
        return None, 0.0
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    page = labels == sizes.argmax()
    coverage = float(page.sum()) / float(page.size)
    if coverage < 0.45:
        return None, coverage

    mask = Image.fromarray((page * 255).astype(np.uint8), "L")
    # Keep a sliver of the paper edge; border-ink cleanup runs before this mask
    # is applied, so a shadow fringe is still recognised as an artefact.
    mask = mask.filter(ImageFilter.MaxFilter(3))
    return mask.resize((w, h), Image.NEAREST), coverage


def bg_median(im: Image.Image) -> Image.Image:
    gray = im.convert("L")
    w, h = gray.size
    ds = max(2, math.ceil(max(w, h) / 1000))
    small = gray.resize((max(1, w // ds), max(1, h // ds)), Image.LANCZOS)
    small = small.filter(ImageFilter.MedianFilter(21))
    small = small.filter(ImageFilter.GaussianBlur(6))
    return small.resize((w, h), Image.BICUBIC)


def dilate(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def hysteresis(strong: np.ndarray, weak: np.ndarray) -> np.ndarray:
    keep = strong & weak
    while True:
        grown = (dilate(keep) & weak) | keep
        if np.array_equal(grown, keep):
            return keep
        keep = grown


def base_scan(im: Image.Image) -> Image.Image:
    gray = im.convert("L")
    background = bg_median(im)
    lightness = np.asarray(gray, dtype=np.float32)
    paper = np.maximum(np.asarray(background, dtype=np.float32), 1.0)
    darkness = np.clip(1.0 - lightness / paper, 0.0, 1.0)
    # The low seed threshold keeps light printed punctuation and full-width stops;
    # hysteresis still prevents disconnected paper show-through from surviving.
    keep = hysteresis(darkness > 0.26, darkness > 0.14)
    alpha = np.clip((darkness - 0.14) / (0.38 - 0.14), 0.0, 1.0)
    ink = np.where(keep, alpha ** 0.85, 0.0)
    result = np.rint(255.0 * (1.0 - ink)).astype(np.uint8)
    return Image.fromarray(result, "L")


def cleanup_border_ink(gray: Image.Image, band_frac: float = 0.025) -> Image.Image:
    """Whiten corner/edge shadow fragments touching the frame boundary.

    Only components cut off by the image border and shallower than a narrow
    band are removed; content that reaches into the page stays untouched.
    """
    ink = np.asarray(gray) < 230
    h, w = ink.shape
    ds = max(2, math.ceil(max(w, h) / 900))
    pad_h, pad_w = (-h) % ds, (-w) % ds
    padded = np.pad(ink, ((0, pad_h), (0, pad_w)), mode="constant")
    hs, ws = padded.shape[0] // ds, padded.shape[1] // ds
    small = padded.reshape(hs, ds, ws, ds).max(axis=(1, 3))
    labels, count = label_mask(small)
    if count == 0:
        return gray
    band_x = max(1, int(w * band_frac))
    band_y = max(1, int(h * band_frac))
    remove = np.zeros((hs, ws), dtype=bool)
    for index in range(1, count + 1):
        ys, xs = np.where(labels == index)
        x0, y0 = int(xs.min()) * ds, int(ys.min()) * ds
        x1, y1 = min(w, int(xs.max()) * ds + ds), min(h, int(ys.max()) * ds + ds)
        remove_component = (
            (x0 <= 1 and x1 <= band_x + ds)
            or (y0 <= 1 and y1 <= band_y + ds)
            or (x1 >= w - ds and w - x0 <= band_x + ds)
            or (y1 >= h - ds and h - y0 <= band_y + ds)
        )
        if remove_component:
            remove[labels == index] = True
    if not remove.any():
        return gray
    blank = Image.fromarray((remove * 255).astype(np.uint8), "L").resize((w, h), Image.NEAREST)
    result = gray.copy()
    result.paste(Image.new("L", result.size, 255), mask=blank)
    return result


def color_seed_mask(im: Image.Image, page_mask: Image.Image | None, alpha: bool = False) -> np.ndarray:
    rgb = np.asarray(im, dtype=np.int16)
    high = rgb.max(axis=2)
    low = rgb.min(axis=2)
    chroma = high - low
    if alpha:
        seed = (chroma * 100 > high * 12) & (chroma > 20) & (high > 45)
    else:
        seed = (chroma * 100 > high * 20) & (chroma > 28) & (high > 45)
    if page_mask is not None:
        seed &= np.asarray(page_mask) > 127
    return seed


def detect_color_boxes(im: Image.Image, page_mask: Image.Image | None):
    """Return padded bounding rectangles for significant coloured objects."""
    seed = color_seed_mask(im, page_mask)
    if not seed.any():
        return []
    w, h = im.size
    ds = max(2, math.ceil(max(w, h) / 1000))
    pad_h, pad_w = (-h) % ds, (-w) % ds
    padded = np.pad(seed, ((0, pad_h), (0, pad_w)), mode="constant")
    hs, ws = padded.shape[0] // ds, padded.shape[1] // ds
    small = padded.reshape(hs, ds, ws, ds).max(axis=(1, 3))
    # Join the separated strokes of stamps and the separate coloured parts of
    # an emblem before computing each object's rectangle.
    radius = max(2, math.ceil(12 / ds))
    grouped = np.asarray(
        Image.fromarray((small * 255).astype(np.uint8), "L").filter(ImageFilter.MaxFilter(2 * radius + 1))
    ) > 0
    labels, count = label_mask(grouped)
    if count == 0:
        return []
    counts = np.bincount(labels.ravel(), minlength=count + 1)
    min_group = max(20, int(0.00006 * hs * ws))
    boxes: list[tuple[int, int, int, int, int]] = []
    for index in range(1, count + 1):
        if counts[index] < min_group:
            continue
        selected = small & (labels == index)
        seed_count = int(selected.sum())
        if seed_count < min_group:
            continue
        ys, xs = np.where(selected)
        boxes.append(
            (
                int(xs.min()) * ds,
                int(ys.min()) * ds,
                min(w, int(xs.max()) * ds + ds),
                min(h, int(ys.max()) * ds + ds),
                seed_count,
            )
        )

    padding = max(4, int(round(0.006 * min(w, h))))
    changed = True
    while changed:
        changed = False
        boxes.sort()
        merged: list[tuple[int, int, int, int, int]] = []
        for x0, y0, x1, y1, seed_count in boxes:
            hit = False
            for pos, (ox0, oy0, ox1, oy1, other_count) in enumerate(merged):
                if (
                    x0 <= ox1 + padding * 2
                    and x1 >= ox0 - padding * 2
                    and y0 <= oy1 + padding * 2
                    and y1 >= oy0 - padding * 2
                ):
                    merged[pos] = (
                        min(x0, ox0),
                        min(y0, oy0),
                        max(x1, ox1),
                        max(y1, oy1),
                        seed_count + other_count,
                    )
                    hit = True
                    changed = True
                    break
            if not hit:
                merged.append((x0, y0, x1, y1, seed_count))
        boxes = merged

    minimum = max(60, int(0.00015 * w * h))
    result = []
    for x0, y0, x1, y1, seed_count in boxes:
        if seed_count < minimum:
            continue
        result.append(
            (
                (
                    max(0, x0 - padding),
                    max(0, y0 - padding),
                    min(w, x1 + padding),
                    min(h, y1 + padding),
                ),
                seed_count,
            )
        )
    result.sort(key=lambda item: (item[0][1], item[0][0]))
    return result


def color_alpha_mask(im: Image.Image, page_mask: Image.Image | None) -> Image.Image:
    seed = color_seed_mask(im, page_mask, alpha=True)
    mask = Image.fromarray((seed * 255).astype(np.uint8), "L")
    return mask.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(0.9))


def apply_color(rgb_scan: Image.Image, source: Image.Image, boxes, alpha_mask: Image.Image) -> Image.Image:
    result = rgb_scan.copy()
    for (x0, y0, x1, y1), _seed_count in boxes:
        crop = source.crop((x0, y0, x1, y1))
        crop = ImageEnhance.Color(crop).enhance(1.25)
        crop = ImageEnhance.Contrast(crop).enhance(1.05)
        crop = ImageEnhance.Brightness(crop).enhance(1.02)
        result.paste(crop, (x0, y0), alpha_mask.crop((x0, y0, x1, y1)))
    return result


def scan_image(source: Image.Image, keep_color: bool, max_edge: int) -> tuple[Image.Image, int]:
    page_mask, _coverage = detect_page_mask(source)
    raw = base_scan(source)
    if page_mask is not None:
        raw = cleanup_border_ink(raw)
        gray = Image.composite(raw, Image.new("L", source.size, 255), page_mask)
    else:
        gray = raw
    result = gray.convert("RGB")
    color_regions = 0
    if keep_color:
        boxes = detect_color_boxes(source, page_mask)
        if boxes:
            alpha = color_alpha_mask(source, page_mask)
            result = apply_color(result, source, boxes, alpha)
            color_regions = len(boxes)

    if max_edge > 0:
        w, h = result.size
        scale = min(max_edge / max(w, h), 3.0)
        if scale > 1.001:
            result = result.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
            result = result.filter(ImageFilter.UnsharpMask(radius=1.0, percent=45, threshold=2))
    return result, color_regions


def natural_key(name: str):
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", name)]


def same_path(left: Path, right: Path) -> bool:
    return os.path.normcase(str(left)) == os.path.normcase(str(right))


def destination_extension(format_name: str, source_suffix: str) -> str:
    if format_name == "same":
        return source_suffix.lower()
    return FORMAT_EXTENSIONS[format_name]


def save_scan(image: Image.Image, destination: Path, quality: int) -> None:
    suffix = destination.suffix.lower()
    pil_format = INPUT_SUFFIX_FORMATS.get(suffix)
    if pil_format is None:
        raise ScanError(f"不支持的输出格式：{suffix or '(无扩展名)'}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(f".{destination.name}.{os.getpid()}.scan-tmp")
    options: dict[str, object] = {}
    if pil_format == "JPEG":
        options.update(quality=quality, optimize=True, dpi=DPI)
    elif pil_format == "WEBP":
        options.update(quality=quality, method=6)
    elif pil_format == "PNG":
        options.update(optimize=True, dpi=DPI)
    elif pil_format == "TIFF":
        options.update(compression="tiff_deflate", dpi=DPI)
    try:
        image.save(temp, format=pil_format, **options)
        os.replace(temp, destination)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def parse_job(job: object) -> dict:
    if not isinstance(job, dict):
        raise ToolOutputError("job must be an object")
    allowed = {"input", "output", "max_edge", "quality", "keep_color", "format", "overwrite"}
    unknown = sorted(set(job) - allowed)
    if unknown:
        raise ToolOutputError(f"unknown job field(s): {', '.join(unknown)}")

    raw_input = job.get("input")
    if not isinstance(raw_input, str) or not raw_input.strip():
        raise ToolOutputError("input must be a non-empty path")
    input_path = Path(raw_input).expanduser()
    if not input_path.is_absolute():
        input_path = Path.cwd() / input_path
    input_path = input_path.resolve()

    raw_output = job.get("output")
    if raw_output is not None and not isinstance(raw_output, str):
        raise ToolOutputError("output must be a string when provided")
    output_path = None
    if isinstance(raw_output, str) and raw_output.strip():
        output_path = Path(raw_output).expanduser()
        if not output_path.is_absolute():
            output_path = Path.cwd() / output_path
        output_path = output_path.resolve()

    max_edge = job.get("max_edge", 2480)
    if not isinstance(max_edge, int) or isinstance(max_edge, bool) or max_edge < 0 or max_edge > 20000:
        raise ToolOutputError("max_edge must be an integer between 0 and 20000")
    quality = job.get("quality", 90)
    if not isinstance(quality, int) or isinstance(quality, bool) or quality < 1 or quality > 100:
        raise ToolOutputError("quality must be an integer between 1 and 100")
    keep_color = job.get("keep_color", True)
    if not isinstance(keep_color, bool):
        raise ToolOutputError("keep_color must be a boolean")
    format_name = job.get("format", "same")
    if not isinstance(format_name, str) or format_name.lower() not in SUPPORTED_FORMATS:
        raise ToolOutputError("format must be one of: same, jpeg, png, webp")
    format_name = format_name.lower()
    overwrite = job.get("overwrite", False)
    if not isinstance(overwrite, bool):
        raise ToolOutputError("overwrite must be a boolean")

    return {
        "input": input_path,
        "output": output_path,
        "max_edge": max_edge,
        "quality": quality,
        "keep_color": keep_color,
        "format": format_name,
        "overwrite": overwrite,
    }


def plan_jobs(config: dict):
    input_path: Path = config["input"]
    output_path: Path | None = config["output"]
    format_name: str = config["format"]
    if not input_path.exists():
        raise ScanError(f"输入路径不存在：{input_path}")

    jobs: list[tuple[Path, Path]] = []
    if input_path.is_dir():
        if output_path is None:
            output_dir = input_path.with_name(input_path.name + "扫描件")
        else:
            if output_path.exists() and output_path.is_file():
                raise ScanError("扫描整个文件夹时，output 必须是输出文件夹")
            if output_path.suffix.lower() in INPUT_SUFFIX_FORMATS and not output_path.exists():
                raise ScanError("扫描整个文件夹时，output 必须是输出文件夹，不能是图片文件路径")
            output_dir = output_path
        same_directory = output_dir.exists() and same_path(input_path, output_dir)
        source_files = sorted(
            (
                item
                for item in input_path.iterdir()
                if item.is_file() and item.suffix.lower() in INPUT_SUFFIX_FORMATS
            ),
            key=lambda item: natural_key(item.name),
        )
        if same_directory:
            source_files = [item for item in source_files if not item.stem.endswith("扫描")]
        if not source_files:
            raise ScanError("没有找到可扫描的图片（支持 JPG/PNG/WEBP/BMP/TIFF）。")
        planned: set[str] = set()
        for source in source_files:
            extension = destination_extension(format_name, source.suffix)
            stem = source.stem + ("扫描" if same_directory else "")
            target = output_dir / (stem + extension)
            jobs.append((source, unique_target(target, planned)))
        return jobs, "folder", output_dir

    if not input_path.is_file():
        raise ScanError(f"输入路径不是图片或文件夹：{input_path}")
    if input_path.suffix.lower() not in INPUT_SUFFIX_FORMATS:
        raise ScanError(f"不支持的图片格式：{input_path.suffix or '(无扩展名)'}（支持 JPG/PNG/WEBP/BMP/TIFF）。")

    explicit_file: Path | None = None
    if output_path is not None and output_path.exists() and output_path.is_dir():
        destination_dir = output_path
    elif output_path is not None and output_path.suffix.lower() in INPUT_SUFFIX_FORMATS:
        explicit_file = output_path
        destination_dir = None
    elif output_path is not None and output_path.exists():
        raise ScanError("output 指向一个已有文件，但扩展名不是支持的图片格式")
    elif output_path is not None:
        destination_dir = output_path
    else:
        destination_dir = None

    if explicit_file is not None:
        if same_path(input_path, explicit_file):
            raise ScanError("输出文件不能覆盖原图，请换一个文件名或输出文件夹。")
        extension = explicit_file.suffix.lower()
        if format_name != "same":
            allowed_extensions = {"jpeg": {".jpg", ".jpeg"}, "png": {".png"}, "webp": {".webp"}}[format_name]
            if extension not in allowed_extensions:
                raise ScanError("output 的扩展名与 format 不一致。")
        return [(input_path, explicit_file)], "file", explicit_file

    if destination_dir is None:
        destination_dir = input_path.parent
    same_directory = destination_dir.exists() and same_path(input_path.parent, destination_dir)
    extension = destination_extension(format_name, input_path.suffix)
    stem = input_path.stem + ("扫描" if same_directory else "")
    target = destination_dir / (stem + extension)
    if same_path(input_path, target):
        raise ScanError("输出文件不能覆盖原图，请换一个输出路径。")
    planned: set[str] = set()
    target = unique_target(target, planned)
    return [(input_path, target)], "file", target


def unique_target(target: Path, planned: set[str]) -> Path:
    key = os.path.normcase(str(target))
    if key not in planned:
        planned.add(key)
        return target
    index = 2
    while True:
        candidate = target.with_name(f"{target.stem}_{index}{target.suffix}")
        key = os.path.normcase(str(candidate))
        if key not in planned:
            planned.add(key)
            return candidate
        index += 1


def ensure_safe_targets(planned: list[tuple[Path, Path]], overwrite: bool) -> None:
    for _source, target in planned:
        if target.exists() and target.is_dir():
            raise ScanError(f"输出路径是一个文件夹，无法写入图片：{target}")
    if overwrite:
        return
    collisions = [str(target) for _source, target in planned if target.exists()]
    if collisions:
        shown = "；".join(collisions[:5])
        more = f" 等 {len(collisions)} 个文件" if len(collisions) > 5 else ""
        raise ScanError(
            f"输出文件已存在：{shown}{more}。请更换输出文件夹，或设置 overwrite=true 覆盖这些文件。"
        )


def run_job(job: object) -> dict:
    config = parse_job(job)
    planned, kind, destination = plan_jobs(config)
    ensure_safe_targets(planned, config["overwrite"])
    files = []
    errors = []
    for source_path, destination_path in planned:
        try:
            source = load_rgb(source_path)
            result, color_regions = scan_image(source, config["keep_color"], config["max_edge"])
            save_scan(result, destination_path, config["quality"])
            files.append(
                {
                    "input": str(source_path),
                    "output": str(destination_path),
                    "width": result.width,
                    "height": result.height,
                    "colorRegions": color_regions,
                }
            )
        except UnidentifiedImageError:
            errors.append({"input": str(source_path), "message": "无法识别为图片，文件可能已损坏或不是受支持的图片格式。"})
        except PermissionError:
            errors.append({"input": str(source_path), "message": "没有读取或写入该文件的权限。"})
        except FileNotFoundError:
            errors.append({"input": str(source_path), "message": "文件不存在。"})
        except Exception as exc:  # one unreadable photo must not kill the batch
            errors.append(
                {
                    "input": str(source_path),
                    "message": f"{type(exc).__name__}: {exc}",
                }
            )
    if not files:
        if errors:
            first = errors[0]
            raise ScanError(f"图片扫描失败：{first['input']}：{first['message']}")
        raise ScanError("没有可扫描的图片。")
    return {
        "ok": True,
        "kind": kind,
        "output": str(destination),
        "count": len(files),
        "files": files,
        "errors": errors,
    }


def emit(payload: dict, code: int) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    sys.stdout.write("\n")
    sys.stdout.flush()
    raise SystemExit(code)


def main() -> None:
    if "--probe" in sys.argv[1:]:
        import PIL

        emit(
            {
                "ok": True,
                "python": platform.python_version(),
                "pillow": PIL.__version__,
                "numpy": np.__version__,
            },
            0,
        )
    try:
        raw = sys.stdin.buffer.read()
        if not raw.strip():
            raise ToolOutputError("empty job")
        job = json.loads(raw.decode("utf-8"))
        payload = run_job(job)
        emit(payload, 0)
    except ScanError as exc:
        emit({"ok": False, "error": str(exc)}, 1)
    except ToolOutputError as exc:
        emit({"ok": False, "error": f"invalid job: {exc}"}, 1)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 1)


if __name__ == "__main__":
    main()
