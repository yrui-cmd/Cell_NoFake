"""离线比较 PDF 嵌入位图及独立图像。匹配只描述像素证据。"""
from __future__ import annotations

import base64
import hashlib
import io
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import pymupdf
from PIL import Image, ImageOps

MAX_PIXELS = 24_000_000
SIDE = 850


@dataclass
class _Picture:
    label: str
    key: str
    size: tuple[int, int]
    rgb: np.ndarray


def _decode(source, label, skipped):
    with Image.open(source) as original:
        w, h = original.size
        if min(w, h) < 64 or w * h < 12000:
            skipped["过小位图"] += 1
            return
        if w * h > MAX_PIXELS:
            skipped["超过单图像素限制"] += 1
            return
        if max(w, h) > 50 * min(w, h):
            skipped["长宽比例过于悬殊的位图"] += 1
            return
        if getattr(original, "n_frames", 1) > 1:
            skipped["多帧文件的后续帧"] += original.n_frames - 1
        pic = ImageOps.exif_transpose(original)
        raw_key = None
        if pic.mode.startswith("I") or pic.mode == "F":
            # Pillow 直接转换 16 位图会将大于 255 的值截断。
            raw_key = pic.mode + "-" + hashlib.sha256(pic.tobytes()).hexdigest()
            raw = np.asarray(pic)
            lo, hi = float(raw.min()), float(raw.max())
            if not np.isfinite([lo, hi]).all() or hi == lo:
                skipped["无有效动态范围的灰度图"] += 1
                return
            scaled = cv.normalize(raw.astype(np.float32), None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)
            pic = Image.fromarray(scaled).convert("RGB")
        elif "A" in pic.getbands() or "transparency" in pic.info:
            rgba = pic.convert("RGBA")
            pic = Image.new("RGB", rgba.size, "white")
            pic.paste(rgba, mask=rgba.getchannel("A"))
        elif pic.mode != "RGB":
            pic = pic.convert("RGB")
        size = pic.size
        key = raw_key or hashlib.sha256(pic.tobytes()).hexdigest()
        pic.thumbnail((SIDE, SIDE), Image.Resampling.LANCZOS)
        rgb = np.asarray(pic)
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        # 剔除近空白区域及稀疏线图。不能仅凭颜色判定图型。
        hist = np.bincount(gray.ravel(), minlength=256) / gray.size
        if gray.std() < 4 or hist.max() > .85 or hist[:9].sum() + hist[247:].sum() > .89:
            skipped["近空白、单色或稀疏线图"] += 1
            return
        return _Picture(label, key, size, rgb)


def _pdf(path, skipped, notes):
    with pymupdf.open(str(path)) as doc:
        if doc.needs_pass:
            notes.append(f"{path.name} 需要密码，已跳过。")
            return
        for i in range(len(doc)):
            page_label = f"{path.name} 第{i+1}页"
            try:
                page = doc[i]
                info = page.get_image_info()
                if not info:
                    skipped["无嵌入位图的页面"] += 1
                    continue
                if sum(t["width"] * t["height"] for t in info) > 60_000_000:
                    notes.append(f"{page_label} 位图总量超过 6000 万像素，跳过该页。")
                    continue
                blocks = page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]
                height = page.cropbox.height
            except Exception:
                notes.append(f"{page_label} 读取失败。")
                continue
            for n, item in enumerate((b for b in blocks if b["type"] == 1), 1):
                x0, y0, x1, y1 = item["bbox"]
                if y1 < .11 * height or y0 > .89 * height or min(x1 - x0, y1 - y0) < 16:
                    skipped["页边或显示尺寸过小的位图"] += 1
                    continue
                label = f"{page_label} 位图{n}（左上角 {x0:.0f}, {y0:.0f} 磅）"
                try:
                    yield _decode(io.BytesIO(item["image"]), label, skipped)
                except Exception:
                    notes.append(f"{label} 解码失败。")


def _read(paths, skipped, notes):
    seen = set()
    for filename in paths:
        path = Path(filename)
        try:
            actual = path.resolve()
            if actual in seen:
                skipped["重复输入的同一路径"] += 1
                continue
            seen.add(actual)
            if path.suffix.lower() == ".pdf":
                yield from _pdf(path, skipped, notes)
            elif path.suffix.lower() in {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".webp", ".bmp"}:
                yield _decode(path, path.name, skipped)
            else:
                notes.append(f"{path.name} 格式不支持，已跳过。")
        except Exception:
            notes.append(f"{path.name} 无法读取或解码，已跳过。")


def _features(gray, sift):
    points, desc = sift.detectAndCompute(gray, None)
    if len(points) < 12:
        return None
    return gray, np.float32([p.pt for p in points]), desc


def _overlap(src, dst, matcher):
    """筛选几何一致、局部灰度及细节均吻合的区域。"""
    if src is None or dst is None:
        return
    a, kp_a, desc_a = src
    b, kp_b, desc_b = dst
    pairs = matcher.knnMatch(desc_a, desc_b, k=2)
    candidates = [p for p, q in pairs if p.distance < .72 * q.distance]
    # 同一目标点不能计为多个独立证据，排除模板线条及重复字形。
    good = {}
    for p in sorted(candidates, key=lambda v: v.distance):
        good.setdefault(tuple(kp_b[p.trainIdx]), p)
    if len(good) < 12:
        return
    x = np.float32([kp_a[p.queryIdx] for p in good.values()])
    y = np.float32([kp_b[p.trainIdx] for p in good.values()])
    transform, inside = cv.estimateAffinePartial2D(x, y, method=cv.RANSAC,
                                                   ransacReprojThreshold=2.5)
    if transform is None:
        return
    inlier = inside.ravel().astype(bool)
    n = int(inlier.sum())
    if n < 12 or n < .45 * len(x):
        return
    ha, hb = cv.convexHull(x[inlier]), cv.convexHull(y[inlier])
    area_a, area_b = cv.contourArea(ha), cv.contourArea(hb)
    if min(area_a, area_b) < 650 or max(area_a / a.size, area_b / b.size) < .055:
        return
    aligned = cv.warpAffine(a, transform, (b.shape[1], b.shape[0]))
    mask = cv.fillConvexPoly(np.zeros_like(b), np.int32(hb), 255)
    interior = cv.erode(mask, np.ones((5, 5), np.uint8)) > 0
    if interior.sum() < 400:
        return
    # 复核灰度低频和纹理高频，避免仅因共享坐标轴而通过。
    def signals(gray):
        sm = cv.GaussianBlur(gray.astype(np.float32), (5, 5), .9)
        return sm[interior], (sm - cv.GaussianBlur(sm, (15, 15), 3))[interior]
    low1, high1 = signals(aligned)
    low2, high2 = signals(b)
    if min(low1.std(), low2.std()) < 7 or min(high1.std(), high2.std()) < 1.5:
        return
    if min(np.mean((v > 10) & (v < 245)) for v in (low1, low2)) < .18:
        return
    r = float(np.corrcoef(low1, low2)[0, 1])
    detail = float(np.corrcoef(high1, high2)[0, 1])
    if r >= .90 and detail >= .68:
        return ha, hb, n, r, detail


def _preview(a, b, hulls=(None, None)):
    sheet = np.full((226, 650, 3), 245, dtype=np.uint8)
    for k, (p, hull) in enumerate(zip((a, b), hulls)):
        h, w = p.rgb.shape[:2]
        scale = min(310/w, 210/h)
        iw, ih = max(1, round(w * scale)), max(1, round(h * scale))
        x, y = k * 325 + (325-iw)//2, (226-ih)//2
        sheet[y:y+ih, x:x+iw] = cv.resize(p.rgb, (iw, ih), interpolation=cv.INTER_AREA)
        pts = np.int32([[x,y],[x+iw,y],[x+iw,y+ih],[x,y+ih]]) if hull is None else (
            np.int32(hull * scale + [x, y]))
        cv.polylines(sheet, [pts], True, (255,255,255), 4, cv.LINE_AA)
        cv.polylines(sheet, [pts], True, (214,48,36), 2, cv.LINE_AA)
    ok, buf = cv.imencode(".jpg", cv.cvtColor(sheet, cv.COLOR_RGB2BGR),
                          [cv.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii") if ok else ""


def scan_images(paths: list[str]) -> dict:
    """按输入顺序读取，精确比较后再匹配不同位图之间的局部区域。"""
    skipped, notes, findings = Counter(), [], []
    groups = {}
    checked = 0
    for p in _read(paths, skipped, notes):
        if p is None:
            continue
        checked += 1
        groups.setdefault((p.size, p.key), []).append(p)
    for reason, count in skipped.items():
        notes.append(f"已跳过{reason}，共 {count} 项。")
    notes += [
        "仅比较不同位图，含同一位图的多次出现。PDF 按嵌入位图及页内出现顺序编号，未还原版面裁切、蒙版和叠字。整页扫描或整幅拼图不会自动拆成子图，纯矢量图不参检。",
        "位图短边至少 64 像素，总像素 1.2 万至 2400 万。多帧文件只取首帧。跳过部分页边图标及低信息量图像。",
        "完全重复按方向校正、透明处合成白底后的 8 位 RGB 像素比较，保留高位深的灰度图按解码值比较，不代表原始文件相同。局部匹配用灰度缩略图，可漏掉小块、低纹理、严重变形或低清图；相同模板与共用通道可能误报。",
    ]
    for g in groups.values():
        if len(g) < 2:
            continue
        a, b = g[:2]
        findings.append(dict(
            rule="I01", title="发现像素完全相同的位图",
            where=" ↔ ".join(p.label for p in g),
            evidence=f"{len(g)} 处位图尺寸均为 {a.size[0]}×{a.size[1]}，解码后像素的 SHA-256 摘要一致。预览显示前两处。",
            review="核对原版面、图注和分组，排除共用对照、示意图、重复排版或同一素材的不同裁切。若表示独立样本，请核对原图和样本编号。",
            preview=_preview(a, b)))
    unique = [g[0] for g in groups.values()]
    if len(unique) < 2:
        notes.append("不足两张不同的有效位图，未做局部相似比对。")
    else:
        sift = cv.SIFT_create(nfeatures=500, contrastThreshold=.025)
        matcher = cv.BFMatcher(cv.NORM_L2)
        gray = [cv.cvtColor(p.rgb, cv.COLOR_RGB2GRAY) for p in unique]
        features = [_features(im, sift) for im in gray]
        weak = sum(f is None for f in features)
        if weak:
            notes.append(f"{weak} 张不同位图的特征点不足，仅做完全重复检查。")
        for i, a in enumerate(unique[:-1]):

            if features[i] is None:
                continue
            mirror = _features(cv.flip(gray[i], 1), sift)
            for j in range(i+1, len(unique)):

                b = unique[j]
                result = _overlap(features[i], features[j], matcher)
                flipped = result is None
                if flipped:
                    result = _overlap(mirror, features[j], matcher)
                if result is None:
                    continue
                ha, hb, n, r, detail = result
                if flipped:
                    ha[:, :, 0] = gray[i].shape[1]-1-ha[:, :, 0]
                variant = "镜像后配准" if flipped else "配准"
                findings.append(dict(
                    rule="I02", title="两幅位图含相似区域，需核对图注",
                    where="、".join(p.label for p in groups[(a.size,a.key)]) + " ↔ " + "、".join(p.label for p in groups[(b.size,b.key)]),
                    evidence=f"{variant}有 {n} 个几何一致的匹配点，区域灰度相关系数 {r:.3f}，细节相关系数 {detail:.3f}。红线圈出匹配点范围，数值不表示造假概率。",
                    review="核对样本、组别和时间点，排除放大框、同一视野不同通道、图表模板及已注明的复用。若标为不同样本，请调取对应原图。",
                    preview=_preview(a,b,(ha,hb))))

    return {"findings": findings, "checked": checked, "notes": notes}
