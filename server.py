"""
Light 上色 V6 本機伺服器（供 iPhone / 平板 / 電腦瀏覽器連線使用）
模型來源：Manga Light Colorizer V6 by sharky172（CC BY-NC-SA 4.0，非商用）
https://huggingface.co/sharky172/manga-light-colorizer

特點：
- 模型只下載一次並永久儲存喺電腦 ./models/，手機端 0MB 下載、唔會閃退
- 支援 JPG / PNG / WEBP / BMP、ZIP / CBZ、EPUB（按 spine 順序）、完整 PDF（PyMuPDF）
- 內建「色彩增強」後處理（鮮明通透／柔美粉彩／電影濃彩／原味 V6）與嘴唇／對白框修正
- 內建輕量手機版網頁（client.html），同 Wi-Fi 或 Tailscale 即可直接喺 iPhone 用
"""

from __future__ import annotations

import io
import os
import posixpath
import re
import socket
import threading
import time
import urllib.request
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image, ImageOps

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CLIENT_HTML = BASE_DIR / "client.html"

SAM_URL = "https://huggingface.co/sharky172/manga-light-colorizer/resolve/main/models/v6_sam_encoder.onnx"
GEN_URL = "https://huggingface.co/sharky172/manga-light-colorizer/resolve/main/models/v6_generator.onnx"
SAM_PATH = MODELS_DIR / "v6_sam_encoder.onnx"
GEN_PATH = MODELS_DIR / "v6_generator.onnx"

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
JOB_TTL_SECONDS = 7200

GRADE_PRESETS: dict[str, dict[str, float]] = {
    "vivid": {"gamma": 1.14, "vibrance": 0.42, "saturation": 0.18, "contrast": 0.10, "warmth": 4.0},
    "pastel": {"gamma": 1.22, "vibrance": 0.30, "saturation": 0.08, "contrast": 0.04, "warmth": 6.0},
    "cinema": {"gamma": 1.06, "vibrance": 0.50, "saturation": 0.24, "contrast": 0.16, "warmth": 2.0},
    "raw": {"gamma": 1.00, "vibrance": 0.00, "saturation": 0.00, "contrast": 0.00, "warmth": 0.0},
}


def natural_key(text: str) -> list[Any]:
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", text)]


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def download_file(url: str, dest: Path, label: str) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"[下載] 開始下載 {label} …")

    def hook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            got = min(total_size, block_num * block_size)
            pct = got * 100 // total_size
            if block_num % 400 == 0 or got == total_size:
                print(f"  {label}: {pct}% ({got // (1024*1024)}/{total_size // (1024*1024)} MB)", flush=True)

    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    tmp.replace(dest)
    print(f"[完成] 已儲存 {dest}")


class ColorizerEngine:
    def __init__(self) -> None:
        self.sam_session: ort.InferenceSession | None = None
        self.gen_session: ort.InferenceSession | None = None
        self.provider: str = ""
        self.lock = threading.Lock()
        self.loading = False
        self.error: str = ""

    def ensure_models_downloaded(self) -> None:
        if not SAM_PATH.exists() or SAM_PATH.stat().st_size < 1024 * 1024:
            download_file(SAM_URL, SAM_PATH, "v6_sam_encoder.onnx (~109MB)")
        if not GEN_PATH.exists() or GEN_PATH.stat().st_size < 1024 * 1024:
            download_file(GEN_URL, GEN_PATH, "v6_generator.onnx (~191MB)")

    def pick_providers(self) -> list[str]:
        avail = ort.get_available_providers()
        preferred = ["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
        chosen = [p for p in preferred if p in avail]
        return chosen or ["CPUExecutionProvider"]

    def load(self) -> None:
        if self.sam_session is not None and self.gen_session is not None:
            return
        with self.lock:
            if self.sam_session is not None and self.gen_session is not None:
                return
            self.loading = True
            self.error = ""
            try:
                self.ensure_models_downloaded()
                providers = self.pick_providers()
                print(f"[模型] 載入中，可用 providers: {providers}")
                self.sam_session = ort.InferenceSession(str(SAM_PATH), providers=providers)
                self.gen_session = ort.InferenceSession(str(GEN_PATH), providers=providers)
                self.provider = self.sam_session.get_providers()[0]
                print(f"[模型] 載入完成！使用：{self.provider}")
            except Exception as e:
                self.error = str(e)
                raise
            finally:
                self.loading = False

    def infer_rgb(
        self,
        rgb: np.ndarray,
        infer_size: int = 640,
        skip_color: bool = True,
        fix_mouth: bool = True,
        restore_dialogue_flag: bool = True,
        gamma: float = 1.14,
        vibrance: float = 0.42,
        saturation: float = 0.18,
        contrast: float = 0.10,
        warmth: float = 4.0,
    ) -> tuple[np.ndarray, str]:
        self.load()
        assert self.sam_session is not None and self.gen_session is not None

        h, w = rgb.shape[:2]
        if skip_color and is_color_page(rgb):
            return rgb.copy(), "彩色頁，原色保留"

        gray_orig = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

        S = int(infer_size)
        sq_rgb = cv2.resize(rgb, (S, S), interpolation=cv2.INTER_AREA)
        gray_sq = cv2.cvtColor(sq_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        L = (gray_sq / 127.5 - 1.0)[None, None, :, :].astype(np.float32)

        gray_1024 = cv2.resize(gray_sq, (1024, 1024), interpolation=cv2.INTER_CUBIC) / 255.0
        sam_input = np.repeat(gray_1024[None, None, :, :], 3, axis=1).astype(np.float32)

        with self.lock:
            sam_out = self.sam_session.run(None, {"rgb_input": sam_input})
            sam_l0, sam_l1 = sam_out[0], sam_out[1]
            wd = np.zeros((1, 1024), dtype=np.float32)
            gen_out = self.gen_session.run(
                None,
                {
                    "L_bw": L,
                    "sam_level0": sam_l0,
                    "sam_level1": sam_l1,
                    "wd14_embedding": wd,
                },
            )

        pred = gen_out[0][0]  # [3, S, S]
        pred_hwc = np.transpose(pred, (1, 2, 0))
        pred_u8 = np.clip((pred_hwc + 1.0) * 127.5, 0, 255).astype(np.uint8)
        out_rgb = cv2.resize(pred_u8, (w, h), interpolation=cv2.INTER_CUBIC)

        if fix_mouth:
            out_rgb = fix_mouth_color(out_rgb)
        out_rgb = enhance_color(out_rgb, gamma, vibrance, saturation, contrast, warmth)
        if restore_dialogue_flag:
            out_rgb = restore_dialogue(gray_orig, out_rgb)

        return out_rgb, f"{S}px · {self.provider}"


def is_color_page(rgb: np.ndarray) -> bool:
    h, w = rgb.shape[:2]
    sw = 320
    sh = max(1, int(round(320 * h / max(1, w))))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    vivid = np.count_nonzero((s > 70) & (v > 40) & (v < 252))
    return (vivid / (sw * sh)) > 0.06 and float(np.mean(s)) > 22.0


def enhance_color(
    rgb: np.ndarray,
    gamma: float = 1.14,
    vibrance: float = 0.42,
    saturation: float = 0.18,
    contrast: float = 0.10,
    warmth: float = 4.0,
) -> np.ndarray:
    if (
        abs(gamma - 1.0) < 0.005
        and abs(vibrance) < 0.005
        and abs(saturation) < 0.005
        and abs(contrast) < 0.005
        and abs(warmth) < 0.5
    ):
        return rgb

    inv_g = 1.0 / max(0.5, gamma)
    idx = np.arange(256, dtype=np.float32)
    lut = np.power(idx / 255.0, inv_g) * 255.0
    if contrast != 0.0:
        dark_guard = np.clip(idx / 32.0, 0.0, 1.0)
        cv = (lut - 128.0) * (1.0 + contrast) + 128.0
        lut = lut * (1.0 - dark_guard) + cv * dark_guard
    lut_u8 = np.clip(lut, 0, 255).astype(np.uint8)
    work = cv2.LUT(rgb, lut_u8).astype(np.float32)

    r = work[:, :, 0]
    g = work[:, :, 1]
    b = work[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    if warmth != 0.0:
        t = np.clip((lum - 24.0) / 224.0, 0.0, 1.0)
        mw = np.sin(t * np.pi)
        r = np.clip(r + warmth * mw, 0, 255)
        b = np.clip(b - warmth * 0.85 * mw, 0, 255)

    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    cur_sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    is_skin = (r > 95) & (r > g) & (g > b) & ((r - b) > 18)
    skin_factor = np.where(is_skin, 0.55, 1.0)
    total_sat = np.maximum(0.0, (1.0 + saturation) + vibrance * (1.0 - cur_sat) * skin_factor)

    luma = 0.299 * r + 0.587 * g + 0.114 * b
    hi_guard = np.where(luma > 240.0, (255.0 - luma) / 15.0, 1.0)
    dark_guard = np.where(luma > 18.0, 1.0, 0.0)
    eff_sat = 1.0 + (total_sat - 1.0) * hi_guard * dark_guard

    out_r = np.clip(luma + (r - luma) * eff_sat, 0, 255)
    out_g = np.clip(luma + (g - luma) * eff_sat, 0, 255)
    out_b = np.clip(luma + (b - luma) * eff_sat, 0, 255)
    return np.stack([out_r, out_g, out_b], axis=2).astype(np.uint8)


def fix_mouth_color(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    total = h * w
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    skin = ((r > 110) & ((r - g) > 10) & ((g - b) > 2) & ((r - b) > 28) & (s > 22) & (s < 200)).astype(np.uint8)
    bad = (((b > (r + 8)) & (b >= g) & (s > 35)) | (v < 85)).astype(np.uint8)

    kernel5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel5)

    n_skin, skin_labels, skin_stats, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
    n_bad, bad_labels, bad_stats, bad_centroids = cv2.connectedComponentsWithStats(bad, connectivity=8)

    candidates: list[dict[str, Any]] = []
    for comp in range(1, n_bad):
        x, y, bw, bh, area = [int(v) for v in bad_stats[comp]]
        if area < total * 0.00006 or area > total * 0.008:
            continue
        if bw < 12 or bw > w * 0.24 or bh < 3 or bh > h * 0.055:
            continue
        if bw / max(1, bh) < 1.9 or area / max(1, bw * bh) < 0.32:
            continue
        pad = max(3, int(round(bh * 0.7)))
        x0, x1 = max(0, x - pad), min(w, x + bw + pad)
        y0, y1 = max(0, y - pad), min(h, y + bh + pad)
        sub = (bad_labels[y0:y1, x0:x1] == comp).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (pad * 2 + 1, pad * 2 + 1))
        ring = (cv2.dilate(sub, k) > 0) & (sub == 0)
        ring_n = int(np.count_nonzero(ring))
        if ring_n == 0:
            continue
        ring_skin_mask = ring & (skin[y0:y1, x0:x1] > 0)
        ring_skin_n = int(np.count_nonzero(ring_skin_mask))
        if ring_skin_n / ring_n < 0.55:
            continue
        top_slice = skin[max(0, y - pad * 2):y, x:x + bw]
        bot_slice = skin[y + bh:min(h, y + bh + pad * 2), x:x + bw]
        if top_slice.size == 0 or float(np.mean(top_slice)) < 0.35:
            continue
        if bot_slice.size == 0 or float(np.mean(bot_slice)) < 0.35:
            continue
        labs = skin_labels[y0:y1, x0:x1][ring_skin_mask]
        labs = labs[labs > 0]
        if labs.size == 0:
            continue
        vals, counts = np.unique(labs, return_counts=True)
        skin_id = int(vals[np.argmax(counts)])
        sx, sy, sbw, sbh, _ = [int(vv) for vv in skin_stats[skin_id]]
        if sbw < bw * 1.6:
            continue
        cx, cy = float(bad_centroids[comp][0]), float(bad_centroids[comp][1])
        cx_rel = (cx - sx) / max(1, sbw)
        if cx_rel < 0.27 or cx_rel > 0.73:
            continue
        if sbh <= sbw * 2.2:
            cy_rel = (cy - sy) / max(1, sbh)
            if cy_rel < 0.46 or cy_rel > 0.96:
                continue
        candidates.append({"comp": comp, "x": x, "y": y, "bw": bw, "bh": bh, "cx": cx, "cy": cy, "area": area})

    keep = [
        c for c in candidates
        if not any(
            o is not c and abs(o["cy"] - c["cy"]) < max(c["bh"], o["bh"]) and abs(o["cx"] - c["cx"]) > (c["bw"] + o["bw"]) * 0.6
            for o in candidates
        )
    ]
    keep.sort(key=lambda c: c["area"], reverse=True)
    keep = keep[:6]
    if not keep:
        return rgb

    out = rgb.astype(np.float32).copy()
    orig = out.copy()
    lum_full = 0.299 * orig[:, :, 0] + 0.587 * orig[:, :, 1] + 0.114 * orig[:, :, 2]
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    for c in keep:
        rx0, ry0 = max(0, c["x"] - 2), max(0, c["y"] - 2)
        rx1, ry1 = min(w, c["x"] + c["bw"] + 2), min(h, c["y"] + c["bh"] + 2)
        mask = (bad_labels[ry0:ry1, rx0:rx1] == c["comp"]).astype(np.uint8)
        mask = cv2.dilate(mask, k3).astype(np.float32)
        m = cv2.GaussianBlur(mask, (3, 3), 0) * 0.94
        lum = lum_full[ry0:ry1, rx0:rx1]
        tr = np.clip(np.where(lum < 70, 90 + lum * 0.9, lum * 1.45 + 40), 0, 255)
        tg = np.clip(np.where(lum < 70, 25 + lum * 0.35, lum * 0.6), 0, 255)
        tb = np.clip(np.where(lum < 70, 40 + lum * 0.4, lum * 0.7), 0, 255)
        a = m[:, :, None]
        target = np.stack([tr, tg, tb], axis=2)
        out[ry0:ry1, rx0:rx1] = out[ry0:ry1, rx0:rx1] * (1.0 - a) + target * a

    return np.clip(out, 0, 255).astype(np.uint8)


def restore_dialogue(gray: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    total = h * w
    white = (gray > 215).astype(np.uint8)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    out = rgb.astype(np.float32).copy()

    for comp in range(1, n_cc):
        x, y, bw, bh, area = [int(v) for v in stats[comp]]
        if area < total * 0.0004 or area > total * 0.035:
            continue
        if bw < 30 or bh < 20 or bw > w * 0.28 or bh > h * 0.32:
            continue
        if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
            continue
        ratio = bw / max(1, bh)
        if ratio < 0.25 or ratio > 3.5 or area / max(1, bw * bh) < 0.5:
            continue

        comp_mask = (labels[y:y + bh, x:x + bw] == comp).astype(np.uint8)
        ff_mask = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
        flooded = comp_mask.copy()
        for sx, sy in ((0, 0), (bw - 1, 0), (0, bh - 1), (bw - 1, bh - 1)):
            if flooded[sy, sx] == 0:
                cv2.floodFill(flooded, ff_mask, (sx, sy), 2)
        filled = (flooded != 2)
        filled_area = int(np.count_nonzero(filled))
        if filled_area == 0:
            continue

        sub_gray = gray[y:y + bh, x:x + bw]
        dark_holes = (filled & (comp_mask == 0) & (sub_gray < 150)).astype(np.uint8)
        dark_area = int(np.count_nonzero(dark_holes))
        nh, _, hstats, _ = cv2.connectedComponentsWithStats(dark_holes, connectivity=8)
        if nh - 1 < 8:
            continue
        if dark_area < filled_area * 0.005 or dark_area > filled_area * 0.12:
            continue
        hole_areas = np.sort(hstats[1:, cv2.CC_STAT_AREA])
        if int(hole_areas[len(hole_areas) // 2]) > filled_area * 0.01:
            continue
        if float(np.mean(sub_gray[comp_mask > 0])) < 232.0:
            continue
        sub_hsv = hsv[y:y + bh, x:x + bw]
        if float(np.mean(sub_hsv[:, :, 1][filled])) > 65.0:
            continue
        if float(np.mean(sub_hsv[:, :, 2][filled])) < 165.0:
            continue

        m = cv2.GaussianBlur(filled.astype(np.float32), (3, 3), 0)[:, :, None]
        mono = np.repeat(sub_gray[:, :, None], 3, axis=2)
        out[y:y + bh, x:x + bw] = out[y:y + bh, x:x + bw] * (1.0 - m) + mono * m

    return np.clip(out, 0, 255).astype(np.uint8)


def bytes_to_rgb(raw: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.array(img, dtype=np.uint8)


def rgb_to_jpeg(rgb: np.ndarray, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def resolve_zip_path(base_dir: str, rel_path: str) -> str:
    clean = unquote(rel_path.split("#")[0].split("?")[0]).replace("\\", "/")
    if clean.startswith("/"):
        return clean.lstrip("/")
    return posixpath.normpath(posixpath.join(base_dir, clean)) if base_dir else posixpath.normpath(clean)


def extract_images_from_zip_bytes(data: bytes, is_epub: bool = False) -> list[tuple[str, bytes]]:
    out: list[tuple[str, bytes]] = []
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        all_names = {}
        img_names = []
        for info in zf.infolist():
            name = info.filename
            base = name.rsplit("/", 1)[-1]
            if info.is_dir() or "__MACOSX/" in name or base.startswith("._"):
                continue
            all_names[name] = name
            if Path(base).suffix.lower() in IMG_EXTS:
                img_names.append(name)
        img_names.sort(key=natural_key)
        ordered = img_names

        if is_epub and "META-INF/container.xml" in all_names:
            try:
                c_xml = zf.read("META-INF/container.xml")
                c_root = ET.fromstring(c_xml)
                opf_path = ""
                for elem in c_root.iter():
                    if elem.tag.endswith("rootfile") and elem.attrib.get("full-path"):
                        opf_path = elem.attrib["full-path"]
                        break
                if opf_path and opf_path in all_names:
                    opf_dir = opf_path.rsplit("/", 1)[0] if "/" in opf_path else ""
                    opf_root = ET.fromstring(zf.read(opf_path))
                    manifest: dict[str, str] = {}
                    spine_ids: list[str] = []
                    for elem in opf_root.iter():
                        if elem.tag.endswith("item") and elem.attrib.get("id") and elem.attrib.get("href"):
                            manifest[elem.attrib["id"]] = resolve_zip_path(opf_dir, elem.attrib["href"])
                        elif elem.tag.endswith("itemref") and elem.attrib.get("idref"):
                            spine_ids.append(elem.attrib["idref"])
                    picked: list[str] = []
                    seen: set[str] = set()
                    img_re = re.compile(r'(?:src|xlink:href|href)\s*=\s*["\']([^"\']+\.(?:png|jpe?g|webp|bmp)(?:\?[^"\']*)?)["\']', re.I)
                    for sid in spine_ids:
                        sp = manifest.get(sid, "")
                        if not sp:
                            continue
                        if Path(sp).suffix.lower() in IMG_EXTS and sp in all_names and sp not in seen:
                            picked.append(sp)
                            seen.add(sp)
                            continue
                        if sp not in all_names:
                            continue
                        pdir = sp.rsplit("/", 1)[0] if "/" in sp else ""
                        html = zf.read(sp).decode("utf-8", errors="ignore")
                        for m in img_re.finditer(html):
                            ip = resolve_zip_path(pdir, m.group(1))
                            if ip in all_names and ip not in seen:
                                picked.append(ip)
                                seen.add(ip)
                    if picked:
                        for n in img_names:
                            if n not in seen:
                                picked.append(n)
                        ordered = picked
            except Exception:
                pass

        for name in ordered:
            out.append((name.rsplit("/", 1)[-1], zf.read(name)))
    return out


def extract_images_from_pdf_bytes(data: bytes, stem: str) -> list[tuple[str, bytes]]:
    if fitz is None:
        raise RuntimeError("尚未安裝 PyMuPDF（pip install pymupdf），無法解析 PDF")
    doc = fitz.open(stream=data, filetype="pdf")
    pages: list[tuple[str, bytes]] = []
    try:
        for i, page in enumerate(doc):
            pix = page.get_pixmap(dpi=150, alpha=False)
            pages.append((f"{stem}_p{i+1:03d}.png", pix.tobytes("png")))
    finally:
        doc.close()
    return pages


# ---------- Jobs & FastAPI ----------
engine = ColorizerEngine()
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


def cleanup_old_jobs() -> None:
    now = time.time()
    with JOBS_LOCK:
        stale = [jid for jid, j in JOBS.items() if now - j["created_at"] > JOB_TTL_SECONDS]
        for jid in stale:
            JOBS.pop(jid, None)


def run_job(job_id: str) -> None:
    job = JOBS[job_id]
    opts = job["options"]
    total = len(job["items"])
    job["status"] = "running"

    try:
        for idx, item in enumerate(job["items"]):
            if job["cancel"]:
                job["status"] = "stopped"
                return
            item["status"] = "running"
            job["current"] = idx + 1
            job["current_name"] = item["name"]
            t0 = time.time()
            try:
                rgb = bytes_to_rgb(item["orig_bytes"])
                out_rgb, info = engine.infer_rgb(
                    rgb,
                    infer_size=opts["infer_size"],
                    skip_color=opts["skip_color"],
                    fix_mouth=opts["fix_mouth"],
                    restore_dialogue_flag=opts["restore_dialogue"],
                    gamma=opts["gamma"],
                    vibrance=opts["vibrance"],
                    saturation=opts["saturation"],
                    contrast=opts["contrast"],
                    warmth=opts["warmth"],
                )
                item["out_bytes"] = rgb_to_jpeg(out_rgb, quality=92)
                item["orig_preview"] = rgb_to_jpeg(rgb, quality=85)
                item["orig_bytes"] = b""  # 釋放原始大檔
                item["status"] = "done"
                item["seconds"] = round(time.time() - t0, 2)
                item["meta"] = f"{info} · {item['seconds']}s"
            except Exception as e:
                item["status"] = "error"
                item["meta"] = str(e)
            job["done"] = idx + 1
        job["status"] = "done"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)


app = FastAPI(title="Light 上色 V6 本機伺服器")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
def serve_client() -> Any:
    if CLIENT_HTML.exists():
        return FileResponse(CLIENT_HTML)
    return HTMLResponse("<h1>找不到 client.html</h1>", status_code=404)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "models_downloaded": SAM_PATH.exists() and GEN_PATH.exists(),
        "models_loaded": engine.sam_session is not None and engine.gen_session is not None,
        "provider": engine.provider or "未載入",
        "loading": engine.loading,
        "error": engine.error,
        "pdf_supported": fitz is not None,
    }


@app.post("/api/jobs")
async def create_job(
    files: list[UploadFile] = File(...),
    infer_size: int = Form(640),
    preset: str = Form("vivid"),
    gamma: float | None = Form(None),
    vibrance: float | None = Form(None),
    saturation: float | None = Form(None),
    contrast: float | None = Form(None),
    warmth: float | None = Form(None),
    skip_color: bool = Form(True),
    fix_mouth: bool = Form(True),
    restore_dialogue: bool = Form(True),
) -> dict[str, Any]:
    cleanup_old_jobs()
    p = GRADE_PRESETS.get(preset, GRADE_PRESETS["vivid"])
    opts = {
        "infer_size": max(256, min(1024, int(infer_size))),
        "skip_color": skip_color,
        "fix_mouth": fix_mouth,
        "restore_dialogue": restore_dialogue,
        "gamma": p["gamma"] if gamma is None else gamma,
        "vibrance": p["vibrance"] if vibrance is None else vibrance,
        "saturation": p["saturation"] if saturation is None else saturation,
        "contrast": p["contrast"] if contrast is None else contrast,
        "warmth": p["warmth"] if warmth is None else warmth,
    }

    items: list[dict[str, Any]] = []
    errors: list[str] = []

    for f in sorted(files, key=lambda x: natural_key(x.filename or "")):
        fname = f.filename or "image.png"
        lower = fname.lower()
        raw = await f.read()
        try:
            if lower.endswith(".epub"):
                for n, b in extract_images_from_zip_bytes(raw, is_epub=True):
                    items.append({"name": n, "orig_bytes": b, "out_bytes": None, "orig_preview": None, "status": "pending", "meta": "排隊中", "seconds": 0})
            elif lower.endswith(".zip") or lower.endswith(".cbz"):
                for n, b in extract_images_from_zip_bytes(raw, is_epub=False):
                    items.append({"name": n, "orig_bytes": b, "out_bytes": None, "orig_preview": None, "status": "pending", "meta": "排隊中", "seconds": 0})
            elif lower.endswith(".pdf"):
                stem = Path(fname).stem
                for n, b in extract_images_from_pdf_bytes(raw, stem):
                    items.append({"name": n, "orig_bytes": b, "out_bytes": None, "orig_preview": None, "status": "pending", "meta": "排隊中", "seconds": 0})
            elif Path(lower).suffix in IMG_EXTS:
                items.append({"name": fname, "orig_bytes": raw, "out_bytes": None, "orig_preview": None, "status": "pending", "meta": "排隊中", "seconds": 0})
        except Exception as e:
            errors.append(f"{fname}: {e}")

    if not items:
        raise HTTPException(status_code=400, detail="找不到有效圖片。" + (" " + "; ".join(errors) if errors else ""))

    job_id = uuid.uuid4().hex[:10]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "created_at": time.time(),
            "status": "queued",
            "cancel": False,
            "error": "",
            "done": 0,
            "total": len(items),
            "current": 0,
            "current_name": "",
            "options": opts,
            "items": items,
            "errors": errors,
        }

    t = threading.Thread(target=run_job, args=(job_id,), daemon=True)
    t.start()
    return {"job_id": job_id, "total": len(items), "errors": errors}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="找不到工作")
    return {
        "job_id": job["id"],
        "status": job["status"],
        "error": job["error"],
        "done": job["done"],
        "total": job["total"],
        "current": job["current"],
        "current_name": job["current_name"],
        "pages": [
            {
                "index": i,
                "name": it["name"],
                "out_name": f"{Path(it['name']).stem}-color.jpg",
                "status": it["status"],
                "meta": it["meta"],
                "seconds": it["seconds"],
            }
            for i, it in enumerate(job["items"])
        ],
    }


@app.post("/api/jobs/{job_id}/stop")
def stop_job(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="找不到工作")
    job["cancel"] = True
    return {"ok": True}


@app.get("/api/jobs/{job_id}/page/{idx}")
def get_job_page(job_id: str, idx: int, kind: str = "out") -> Response:
    job = JOBS.get(job_id)
    if not job or idx < 0 or idx >= len(job["items"]):
        raise HTTPException(status_code=404, detail="找不到頁面")
    item = job["items"][idx]
    data = item["orig_preview"] if kind == "orig" else item["out_bytes"]
    if not data:
        raise HTTPException(status_code=404, detail="頁面尚未處理完成")
    out_name = f"{Path(item['name']).stem}-color.jpg"
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Content-Disposition": f'inline; filename="{out_name}"'},
    )


@app.get("/api/jobs/{job_id}/zip")
def get_job_zip(job_id: str) -> Response:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="找不到工作")
    buf = io.BytesIO()
    count = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for i, it in enumerate(job["items"]):
            if it["status"] == "done" and it["out_bytes"]:
                out_name = f"{i+1:03d}_{Path(it['name']).stem}-color.jpg"
                zf.writestr(out_name, it["out_bytes"])
                count += 1
    if count == 0:
        raise HTTPException(status_code=400, detail="尚未有完成頁面")
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="light-v6-{job_id}.zip"'},
    )


@app.post("/api/colorize")
async def colorize_single(
    image: UploadFile = File(...),
    infer_size: int = Form(640),
    preset: str = Form("vivid"),
    skip_color: bool = Form(True),
    fix_mouth: bool = Form(True),
    restore_dialogue: bool = Form(True),
) -> Response:
    raw = await image.read()
    rgb = bytes_to_rgb(raw)
    p = GRADE_PRESETS.get(preset, GRADE_PRESETS["vivid"])
    out_rgb, _ = engine.infer_rgb(
        rgb,
        infer_size=infer_size,
        skip_color=skip_color,
        fix_mouth=fix_mouth,
        restore_dialogue_flag=restore_dialogue,
        **p,
    )
    return Response(content=rgb_to_jpeg(out_rgb, quality=92), media_type="image/jpeg")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    lan_ip = get_lan_ip()
    print("=" * 56)
    print("  Light 上色 V6 本機伺服器啟動中")
    print(f"  電腦開啟：  http://127.0.0.1:{port}")
    print(f"  iPhone開啟：http://{lan_ip}:{port}  （需同一個 Wi-Fi）")
    print("=" * 56)
    uvicorn.run(app, host="0.0.0.0", port=port)
