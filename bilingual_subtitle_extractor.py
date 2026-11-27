# -*- coding: utf-8 -*-
"""bilingual_subtitle_extractor.py

从视频里提取「英文原句 + 中文翻译」对照字幕（抽帧 + 画面差分 + 区域 OCR）。

流程：
1. 开场在识别时间范围内抽样若干帧，全画面 OCR：找出几乎每帧都在同一位置的
   固定浮层文字（台标 / 频道名 / 水印），并用其余文字框推算「字幕带」；
2. 采样帧先做缩略灰度差分，画面没变就跳过，变了才 OCR，且只 OCR 字幕带；
3. OCR 结果按「位置 + 颜色」剔除浮层文字，压在浮层上的混合框裁出来二次识别；
4. 分行：按中英文各自字高的纵向中心容差归行，行内按左边缘、行间按上边界；
5. 切掉行内 // 包住的音标、丢掉页码，再分中英文、与最近几帧做相似度去重；
6. 攒够 N 帧写一个 txt 分片。

运行：python bilingual_subtitle_extractor.py [视频路径] [输出目录]
"""

import difflib
import os
import re
import sys

import cv2
import numpy as np
from rapidocr import RapidOCR

# ===================== 用户配置 =====================
VIDEO_PATH = r"C:\Users\howma\Downloads\全英交流,无非是这500句,美国人一定会说的英文口语。先听,再模仿,反复练习,直到能够自然地脱口而出【从零开始学英语】零基础学英语.mp4"
OUTPUT_DIR = r"C:\Users\howma\Downloads\out"
OUTPUT_PREFIX = "ocr_part"

SAMPLE_INTERVAL_SEC = 12         # 每多少秒取一帧检测
FRAME_DIFF_THRESHOLD = 2.0      # 缩略灰度平均差，超过才算画面变了
OCR_SCORE_THRESHOLD = 0.45      # 单框置信度下限
TEXT_SIMILAR_THRESHOLD = 0.85   # 与最近几帧文本的相似度，超过视为重复
FRAMES_PER_FILE = 100           # 每多少个识别帧写一个分片
ROW_TOLERANCE_RATIO = 0.5       # 同一行判定：两个框的纵向中心相差不到「字高 × 这个比例」

START_TIME = "00:00:00"         # 支持 mm:ss 或 hh:mm:ss
END_TIME = None                 # None 表示视频结尾

DETECT_STATIC_OVERLAY = True    # 开场检测固定浮层（台标 / 水印）
OVERLAY_SAMPLE_COUNT = 12       # 抽样多少帧比对
OVERLAY_MIN_RATIO = 0.6         # 同一位置同一段文字至少在这么多比例的抽样帧里出现

CROP_SUBTITLE = True
CROP_AUTO = True                # True = 用开场 OCR 推算字幕带，失败回落到 CROP_RATIOS_FALLBACK
CROP_RATIOS_FALLBACK = (0.10, 0.25, 0.92, 0.92)   # 相对整帧的 x1, y1, x2, y2

WRITE_TIMESTAMP = False         # True = 每帧文本前加 [hh:mm:ss]
DEBUG_PRINT = False             # True = 打印每帧每框的识别明细
# ==================================================

# ===================== 内部调参 =====================
OVERLAY_GROUP_DIST = 45.0       # 判定同一段浮层文字的中心距离（像素）
OVERLAY_GROUP_SIMILARITY = 0.8  # 判定同一段浮层文字的文本相似度
OVERLAY_MIN_OCR_SCORE = 0.35
OVERLAY_MERGE_IOU = 0.3         # 两个浮层框重叠到这个比例就合并
OVERLAY_PAD_PX = 6              # 浮层框外扩，避免边缘残留

OVERLAY_IGNORE_OVERLAP = 0.15   # 与浮层重叠低于此比例 → 当作正文，直接保留
OVERLAY_FULL_OVERLAP = 0.55     # 与浮层重叠高于此比例 → 当作全压在浮层上
COLOR_TOLERANCE = 70.0          # BGR 颜色距离，判断文字是否与浮层同色
MAX_REOCR_PER_FRAME = 3         # 每帧最多二次识别次数，控制耗时
RECENT_TEXT_WINDOW = 6          # 去重时回看最近多少个已写入帧
# ==================================================

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

OCR_ENGINE = RapidOCR()
_COMPARE_STRIP_PATTERN = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")


def ocr_text_boxes(image):
    """统一成 [(四点框, 文字, 分数), ...]，没有结果返回空列表。"""
    res = OCR_ENGINE(image)
    if res is None:
        return []
    boxes = getattr(res, "boxes", None)
    texts = getattr(res, "txts", None)
    scores = getattr(res, "scores", None)
    if boxes is None or texts is None or len(texts) == 0:
        return []
    if scores is None:
        scores = [0.0] * len(texts)
    return [(box, text, score) for box, text, score in zip(boxes, texts, scores)]


def to_score(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def is_chinese_line(line: str) -> bool:
    """按非空白字符里汉字的占比判断这条是不是中文。"""
    compact = re.sub(r"\s+", "", line)
    if not compact:
        return False
    chinese_count = sum(1 for ch in compact if "\u4e00" <= ch <= "\u9fff")
    return chinese_count / len(compact) > 0.3


def split_bilingual_lines(lines):
    """把一帧的文本行拆成 (英文串, 中文串)，各自按原顺序拼接。"""
    english_parts, chinese_parts = [], []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        parts = chinese_parts if is_chinese_line(stripped) else english_parts
        parts.append(stripped)
    return " ".join(english_parts), " ".join(chinese_parts)


def hms_to_seconds(time_text: str) -> float:
    """把 mm:ss / hh:mm:ss（可带小数）转成秒。"""
    parts = time_text.strip().split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"时间格式错误，请用 mm:ss 或 hh:mm:ss，当前输入：{time_text}")
    total = 0.0
    try:
        for part in parts:
            total = total * 60 + float(part)
    except ValueError:
        raise ValueError(f"时间格式错误，请用 mm:ss 或 hh:mm:ss，当前输入：{time_text}") from None
    return total


def format_seconds(seconds: float) -> str:
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def box_bounding_rect(box):
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    # 转成普通 float，后面拼日志、算比例都不会冒出 np.float32 的原始输出
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def rect_center(rect):
    return (rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0


def point_distance(point_a, point_b) -> float:
    return ((point_a[0] - point_b[0]) ** 2 + (point_a[1] - point_b[1]) ** 2) ** 0.5


def normalize_for_compare(text: str) -> str:
    """统一大小写、去掉空白与标点，只留可比对的主体字符。"""
    return _COMPARE_STRIP_PATTERN.sub("", text.lower())


def text_similarity(left: str, right: str) -> float:
    """序列相似度，比"字符集合重合率"更能区分换了个说法的句子。"""
    norm_left = normalize_for_compare(left)
    norm_right = normalize_for_compare(right)
    if not norm_left or not norm_right:
        return 0.0
    return difflib.SequenceMatcher(None, norm_left, norm_right).ratio()


def crop_by_ratio(frame, ratios):
    """按比例裁一块，返回 (裁剪图, 左上角偏移)。"""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = ratios
    px1 = max(0, min(int(width * x1), width - 1))
    px2 = max(1, min(int(width * x2), width))
    py1 = max(0, min(int(height * y1), height - 1))
    py2 = max(1, min(int(height * y2), height))
    if px2 <= px1 or py2 <= py1:
        return frame, (0, 0)
    return frame[py1:py2, px1:px2], (px1, py1)


def dominant_text_color(image, rect):
    """取区域内「文字」的主色(BGR)：先找背景主色，再在前景里取最大颜色簇。"""
    x1, y1, x2, y2 = [int(round(v)) for v in rect]
    height, width = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None

    region_pixels = image[y1:y2, x1:x2].reshape(-1, 3).astype(np.float32)
    if region_pixels.shape[0] < 60:
        return None

    # 粗略量化到 16 级，统计出现最多的颜色当作背景
    quantized = (region_pixels // 16).astype(np.int32)
    packed_keys = (quantized[:, 0] << 12) + (quantized[:, 1] << 6) + quantized[:, 2]
    unique_keys, counts = np.unique(packed_keys, return_counts=True)
    background_bgr = region_pixels[packed_keys == unique_keys[int(counts.argmax())]].mean(axis=0)

    # 离背景足够远的像素算前景（文字）
    foreground_pixels = region_pixels[np.linalg.norm(region_pixels - background_bgr, axis=1) > 45]
    if foreground_pixels.shape[0] < 15:
        return None

    quantized_fg = (foreground_pixels // 24).astype(np.int32)
    packed_fg = (quantized_fg[:, 0] << 12) + (quantized_fg[:, 1] << 6) + quantized_fg[:, 2]
    unique_fg, counts_fg = np.unique(packed_fg, return_counts=True)
    return foreground_pixels[packed_fg == unique_fg[int(counts_fg.argmax())]].mean(axis=0)


def fill_rect(image, rect, color=None, pad=1):
    """把一块区域涂成纯色；color=None 时用该区域自身背景主色。"""
    x1, y1, x2, y2 = [int(round(v)) for v in rect]
    height, width = image.shape[:2]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(width, x2 + pad), min(height, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return image
    if color is None:
        flat_pixels = image[y1:y2, x1:x2].reshape(-1, 3).astype(np.int32)
        quantized = flat_pixels // 16
        packed_keys = (quantized[:, 0] << 12) + (quantized[:, 1] << 6) + quantized[:, 2]
        unique_keys, counts = np.unique(packed_keys, return_counts=True)
        color = tuple(
            np.round(flat_pixels[packed_keys == unique_keys[int(counts.argmax())]].mean(axis=0)).astype(int)
        )
    image[y1:y2, x1:x2] = color
    return image


def detect_static_overlay(cap, frame_start, frame_end=None,
                          sample_count=OVERLAY_SAMPLE_COUNT,
                          min_ratio=OVERLAY_MIN_RATIO,
                          verbose=True):
    """抽样找固定浮层文字，顺带推算字幕带和音标屏蔽带。

    返回 (overlay_infos, crop_ratios)；crop_ratios 为 None 表示字幕带推算不可靠。
    """
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or total_frames <= 1:
        print("[warn] 读不到视频帧数，跳过开场检测")
        return [], None

    range_end = min(total_frames, frame_end) if frame_end else total_frames
    range_start = max(0, min(frame_start, range_end - 1))
    range_span = max(1, range_end - range_start)
    sample_frame_idxs = [
        min(max(range_start + int(range_span * (i + 0.5) / sample_count), 0), total_frames - 1)
        for i in range(sample_count)
    ]

    groups, used_samples, reference_frame = [], 0, None
    all_rects = []          # 所有通过分数线的框，用来推算字幕带

    for sample_idx, frame_idx in enumerate(sample_frame_idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        used_samples += 1
        if reference_frame is None:
            reference_frame = frame.copy()

        for box, text, score in ocr_text_boxes(frame):
            if not text or not text.strip():
                continue
            if to_score(score) < OVERLAY_MIN_OCR_SCORE:
                continue

            rect = box_bounding_rect(box)
            all_rects.append(rect)
            center = rect_center(rect)
            normalized_text = re.sub(r"\s+", "", text).lower()

            for group in groups:
                if point_distance(center, (group["cx"], group["cy"])) <= OVERLAY_GROUP_DIST and \
                        difflib.SequenceMatcher(None, normalized_text, group["text"]).ratio() >= OVERLAY_GROUP_SIMILARITY:
                    group["rect"] = [min(group["rect"][0], rect[0]), min(group["rect"][1], rect[1]),
                                     max(group["rect"][2], rect[2]), max(group["rect"][3], rect[3])]
                    group["cx"], group["cy"] = rect_center(group["rect"])
                    group["sample_idxs"].add(sample_idx)
                    break
            else:
                groups.append({"rect": list(rect), "cx": center[0], "cy": center[1],
                               "text": normalized_text, "sample_idxs": {sample_idx}})

    if used_samples == 0:
        return [], None

    min_hits = max(3, int(round(min_ratio * used_samples)))
    static_groups = [g for g in groups if len(g["sample_idxs"]) >= min_hits]

    # 合并互相重叠的浮层框，避免同一块文字被切成几条
    merged_rects = []
    for group in sorted(static_groups,
                        key=lambda g: (g["rect"][2] - g["rect"][0]) * (g["rect"][3] - g["rect"][1]),
                        reverse=True):
        for merged in merged_rects:
            ix1, iy1 = max(merged[0], group["rect"][0]), max(merged[1], group["rect"][1])
            ix2, iy2 = min(merged[2], group["rect"][2]), min(merged[3], group["rect"][3])
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            intersection = (ix2 - ix1) * (iy2 - iy1)
            smaller_area = min((merged[2] - merged[0]) * (merged[3] - merged[1]),
                               (group["rect"][2] - group["rect"][0]) * (group["rect"][3] - group["rect"][1]))
            if intersection / smaller_area > OVERLAY_MERGE_IOU:
                merged[0], merged[1] = min(merged[0], group["rect"][0]), min(merged[1], group["rect"][1])
                merged[2], merged[3] = max(merged[2], group["rect"][2]), max(merged[3], group["rect"][3])
                break
        else:
            merged_rects.append(list(group["rect"]))

    overlay_infos = [
        {"rect": [r[0] - OVERLAY_PAD_PX, r[1] - OVERLAY_PAD_PX,
                  r[2] + OVERLAY_PAD_PX, r[3] + OVERLAY_PAD_PX],
         "color": dominant_text_color(reference_frame, r)}
        for r in merged_rects
    ]

    if verbose:
        print(f"[overlay] 抽样 {used_samples} 帧，命中≥{min_hits} 帧的固定文字块 {len(overlay_infos)} 处，"
              f"坐标：{[info['rect'] for info in overlay_infos]}")

    # ---- 用剩余（非浮层）文字框推算字幕带 ----
    crop_ratios = None
    if reference_frame is not None and all_rects:
        height, width = reference_frame.shape[:2]
        subtitle_rects = [r for r in all_rects
                          if not any(ov["rect"][0] <= rect_center(r)[0] <= ov["rect"][2] and
                                     ov["rect"][1] <= rect_center(r)[1] <= ov["rect"][3]
                                     for ov in overlay_infos)]

        if subtitle_rects:
            # 用分位值当字幕带：去掉个别离群框（页码、浮层），不做可靠性拒绝
            top_edge = np.percentile([r[1] for r in subtitle_rects], 10)
            bottom_edge = np.percentile([r[3] for r in subtitle_rects], 90)
            left_edge = np.percentile([r[0] for r in subtitle_rects], 5)
            right_edge = np.percentile([r[2] for r in subtitle_rects], 95)
            pad_y, pad_x = int(height * 0.03), int(width * 0.015)
            y1 = max(0, top_edge - pad_y)
            y2 = min(height, bottom_edge + pad_y)
            x1 = max(0, left_edge - pad_x)
            x2 = min(width, right_edge + pad_x)
            if x2 - x1 >= width * 0.25 and y2 - y1 >= height * 0.08:
                crop_ratios = (round(float(x1) / width, 3), round(float(y1) / height, 3),
                               round(float(x2) / width, 3), round(float(y2) / height, 3))
                if verbose:
                    print(f"[crop] 自动字幕带比例={crop_ratios}  "
                          f"(像素 {int(x1)}-{int(x2)}, {int(y1)}-{int(y2)}，基于 {len(subtitle_rects)} 个文字框)")
            elif verbose:
                print("[crop] 自动字幕带不可靠，回落到 CROP_RATIOS_FALLBACK")

    return overlay_infos, crop_ratios


def reocr_mixed_box(item, frame, overlay_rect, pad=3):
    """混合框：裁出来，只遮掉落在浮层内的部分，再 OCR 一次。"""
    rect = box_bounding_rect(item[0])
    height, width = frame.shape[:2]
    x1, y1 = max(0, int(rect[0]) - pad), max(0, int(rect[1]) - pad)
    x2, y2 = min(width, int(rect[2]) + pad), min(height, int(rect[3]) + pad)
    if x2 - x1 < 6 or y2 - y1 < 6:
        return None

    box_image = frame[y1:y2, x1:x2].copy()
    mx1, my1 = max(0, overlay_rect[0] - x1), max(0, overlay_rect[1] - y1)
    mx2, my2 = min(x2 - x1, overlay_rect[2] - x1), min(y2 - y1, overlay_rect[3] - y1)
    if mx2 > mx1 and my2 > my1:
        fill_rect(box_image, (mx1, my1, mx2, my2))

    return " ".join(text.strip() for _, text, _ in ocr_text_boxes(box_image) if text and text.strip())


def filter_overlay_boxes(items, frame, overlay_infos):
    """位置 + 颜色判定；混合框二次识别。返回 (保留项, 剔除数, 二次识别次数)。"""
    if not overlay_infos or not items:
        return items, 0, 0

    kept, dropped_count, reocr_count = [], 0, 0
    for item in items:
        rect = box_bounding_rect(item[0])
        box_area = max(1.0, (rect[2] - rect[0]) * (rect[3] - rect[1]))

        best_overlay, overlap_ratio = None, 0.0
        for overlay in overlay_infos:
            overlay_rect = overlay["rect"]
            ix1, iy1 = max(rect[0], overlay_rect[0]), max(rect[1], overlay_rect[1])
            ix2, iy2 = min(rect[2], overlay_rect[2]), min(rect[3], overlay_rect[3])
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            current_ratio = (ix2 - ix1) * (iy2 - iy1) / box_area
            if current_ratio > overlap_ratio:
                best_overlay, overlap_ratio = overlay, current_ratio

        if best_overlay is None or overlap_ratio < OVERLAY_IGNORE_OVERLAP:
            kept.append(item)          # 不挨着浮层 → 正文
            continue

        same_color = None
        if best_overlay.get("color") is not None:
            box_color = dominant_text_color(frame, rect)
            if box_color is not None:
                same_color = float(np.linalg.norm(np.asarray(box_color) - np.asarray(best_overlay["color"]))) <= COLOR_TOLERANCE

        fully_covered = overlap_ratio >= OVERLAY_FULL_OVERLAP
        if fully_covered and same_color is True:
            dropped_count += 1         # 全压在浮层上且同色 → 丢弃
            continue

        if not fully_covered or same_color is False:
            if reocr_count < MAX_REOCR_PER_FRAME:
                new_text = reocr_mixed_box(item, frame, best_overlay["rect"])
                reocr_count += 1
                if new_text is None:
                    kept.append(item)
                elif new_text.strip():
                    kept.append((item[0], new_text, item[2]))
                else:
                    dropped_count += 1
                continue

        kept.append(item)

    return kept, dropped_count, reocr_count


def group_into_rows(items):
    """把散落的文字框归成行：按「纵向中心」归行，行内按左边缘从左到右。

    归行阈值取半个字高，而且**中英文各算各的字高**（英文框常常比中文框高），
    只有两边都判定为"够近"才归同一行，避免一方字号大把阈值撑宽、误并上下两行。
    """
    boxes = []
    for item in items:
        if to_score(item[2]) < OCR_SCORE_THRESHOLD:
            continue
        # 纯音标行既不出现在结果里，也不该参与"字高"统计（它通常比正文小很多）
        if not strip_phonetic_segments(str(item[1])):
            continue
        rect = box_bounding_rect(item[0])
        boxes.append({"rect": rect, "item": item,
                      "lang": "cn" if is_chinese_line(str(item[1])) else "en"})

    if not boxes:
        return []

    # 中英文分别取字高中位数
    heights_by_lang = {"cn": [], "en": []}
    for box in boxes:
        heights_by_lang[box["lang"]].append(box["rect"][3] - box["rect"][1])
    overall_median = float(np.median([h for heights in heights_by_lang.values() for h in heights]))
    tolerance_by_lang = {
        lang: ROW_TOLERANCE_RATIO * float(np.median(heights)) if heights
        else ROW_TOLERANCE_RATIO * overall_median
        for lang, heights in heights_by_lang.items()
    }

    rows = []
    for box in sorted(boxes, key=lambda b: (b["rect"][1] + b["rect"][3]) / 2.0):
        center_y = (box["rect"][1] + box["rect"][3]) / 2.0
        for row in rows:
            tolerance = min(tolerance_by_lang[box["lang"]], tolerance_by_lang[row["lang"]])
            if abs(center_y - row["center_y"]) <= tolerance:
                row["boxes"].append(box)
                row["center_y"] = np.mean([(b["rect"][1] + b["rect"][3]) / 2.0 for b in row["boxes"]])
                break
        else:
            rows.append({"center_y": center_y, "lang": box["lang"], "boxes": [box]})

    rows.sort(key=lambda row: min(b["rect"][1] for b in row["boxes"]))
    result_rows = []
    for row in rows:
        row["boxes"].sort(key=lambda b: b["rect"][0])
        text = " ".join(str(b["item"][1]).strip() for b in row["boxes"]).strip()
        if not text:
            continue
        rect = [min(b["rect"][0] for b in row["boxes"]), min(b["rect"][1] for b in row["boxes"]),
                max(b["rect"][2] for b in row["boxes"]), max(b["rect"][3] for b in row["boxes"])]
        result_rows.append({"rect": rect, "text": text})
    return result_rows


def _looks_like_phonetic(body: str) -> bool:
    """斜杠里的内容像不像音标：带非 ASCII 音标符号，或至少两个词。"""
    if any(ord(ch) > 127 for ch in body):
        return True
    return len([token for token in body.split() if token]) >= 2


_SLASH_SEGMENT_PATTERN = re.compile(r"\s*/([^/]{3,80})/\s*")


def strip_phonetic_segments(text: str) -> str:
    """切掉行内被 // 包住的音标片段，保留同一行的英文正文。

    `This coffee tastes bitter / ðɪs ˈkɔfi /` → `This coffee tastes bitter`
    整行只有音标时返回空串；`and/or`、`either / or` 这类普通斜杠不动。
    """
    def _replace(match):
        return " " if _looks_like_phonetic(match.group(1)) else match.group(0)

    cleaned = re.sub(r"\s{2,}", " ", _SLASH_SEGMENT_PATTERN.sub(_replace, text)).strip()

    # 兜底：裁到或识别丢了结尾斜杠，只剩开头的 "/ 音标…"，把尾巴切掉
    if "/" in cleaned:
        head, _, tail = cleaned.rpartition("/")
        tokens = [token for token in tail.split() if token]
        # 斜杠前面要有空格（或整行以 / 开头），"and/or" 这种粘着的不动
        spaced_slash = head == "" or head.endswith((" ", "\t"))
        if spaced_slash and len(tokens) >= 2 and _looks_like_phonetic(tail):
            cleaned = head.strip()

    if cleaned and all(ch in "（）()[]「」【】<>《》,，.。:：;；-—/ " for ch in cleaned):
        return ""
    return cleaned


def is_page_number(text: str) -> bool:
    """页码：整块就是一个不超过 4 位的纯数字。

    正文字幕里的数字总是和文字同一个框，不会单独成块，所以不必再限定"在画面顶部"。
    """
    stripped = text.strip()
    return stripped.isdigit() and len(stripped) <= 4


def split_page_numbers(items, verbose=False):
    """把单独成块的纯数字挑出来另存，不让它混进正文行或行内排序。"""
    content_items, page_numbers = [], []
    for item in items:
        if is_page_number(str(item[1])):
            page_numbers.append(str(item[1]).strip())
            continue
        content_items.append(item)
    if page_numbers and verbose:
        print(f"[filter] 提取页码：{page_numbers}")
    return content_items, page_numbers


def filter_noise_rows(rows, verbose=False):
    """切掉音标段，返回纯文本行列表（保持原有上下顺序）。"""
    kept_lines = []
    for row in rows:
        text = strip_phonetic_segments(row["text"])
        if not text:                       # 整行只有 /音标/，切完就空了
            if verbose:
                print(f"[filter] 丢弃纯音标行：{row['text']}")
            continue
        if text != row["text"] and verbose:
            print(f"[filter] 切除行内音标：{row['text']} → {text}")
        kept_lines.append(text)
    return kept_lines


def clear_previous_chunks(out_dir, prefix):
    """只清理本脚本上次生成的分片，不删目录里的其它文件。"""
    if not os.path.isdir(out_dir):
        return
    for filename in os.listdir(out_dir):
        if filename.startswith(prefix + "_") and filename.endswith(".txt"):
            os.remove(os.path.join(out_dir, filename))


def save_text_chunk(frame_items, out_dir, prefix, part_index):
    """frame_items: [(帧时间, 英文, 中文), ...]"""
    os.makedirs(out_dir, exist_ok=True)
    file_path = os.path.join(out_dir, f"{prefix}_{part_index:02d}.txt")
    with open(file_path, "w", encoding="utf-8") as file:
        for frame_time, english_text, chinese_text in frame_items:
            stamp = f"[{format_seconds(frame_time)}] " if WRITE_TIMESTAMP else ""
            if english_text:
                file.write(stamp + english_text + "\n")
            if chinese_text:
                file.write(chinese_text + "\n")
            file.write("\n")
    print(f"[save] 已写入分片：{file_path}（{len(frame_items)} 个识别帧）")


def run_pipeline(cap):
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or total_frames <= 0:
        print("[error] 读不到 fps / 帧数，无法处理")
        return

    print(f"[info] 视频总长 {total_frames / fps:.1f}s，fps={fps:.2f}，分辨率 W={width} H={height}")

    start_frame = int(hms_to_seconds(START_TIME) * fps)
    end_seconds = hms_to_seconds(END_TIME) if END_TIME is not None else None
    end_frame = min(total_frames, int(end_seconds * fps) + 1) if end_seconds is not None else None
    print(f"[info] 识别范围：{START_TIME} ~ {END_TIME if END_TIME is not None else '视频结尾'}")
    print(f"[info] 输出目录：{OUTPUT_DIR}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    clear_previous_chunks(OUTPUT_DIR, OUTPUT_PREFIX)

    overlay_infos, auto_crop = (
        detect_static_overlay(cap, start_frame, end_frame)
        if DETECT_STATIC_OVERLAY else ([], None)
    )
    crop_ratios = auto_crop if (CROP_AUTO and auto_crop) else CROP_RATIOS_FALLBACK
    print(f"[info] 实际裁剪比例：{crop_ratios}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_step = max(1, int(fps * SAMPLE_INTERVAL_SEC))

    frame_index = start_frame
    pending_frames = []             # [(帧时间, 英文, 中文)]
    recent_texts = []
    part_index = 1
    previous_thumb_gray = None

    while True:
        frame_time = frame_index / fps
        if end_seconds is not None and frame_time > end_seconds:
            print("[stop] 到达结束时间，停止识别")
            break

        if (frame_index - start_frame) % frame_step != 0:
            # 非采样帧只推进指针，不解码，省大量 IO
            if not cap.grab():
                print(f"[warn] 视频读取结束，最后处理时间约 {frame_time:.1f}s")
                break
            frame_index += 1
            continue

        has_frame, frame = cap.read()
        if not has_frame:
            print(f"[warn] 视频读取结束，最后处理时间约 {frame_time:.1f}s")
            break

        thumb_gray = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
        if previous_thumb_gray is None:
            previous_thumb_gray = thumb_gray
            frame_index += 1
            continue

        frame_diff = cv2.absdiff(thumb_gray, previous_thumb_gray).mean()
        previous_thumb_gray = thumb_gray
        should_ocr = frame_diff >= FRAME_DIFF_THRESHOLD
        print(f"[diff] {format_seconds(frame_time)} 差异={frame_diff:5.2f} 触发={should_ocr}")
        if not should_ocr:
            frame_index += 1
            continue

        # 每帧只把字幕带送 OCR；坐标之后加回整帧
        if CROP_SUBTITLE:
            ocr_image, offset = crop_by_ratio(frame, crop_ratios)
        else:
            ocr_image, offset = frame, (0, 0)

        recognized = ocr_text_boxes(ocr_image)
        offset_x, offset_y = offset
        if offset_x or offset_y:
            recognized = [([[p[0] + offset_x, p[1] + offset_y] for p in box], text, score)
                          for box, text, score in recognized]

        if DEBUG_PRINT:
            for box, text, score in recognized:
                print(f"    [{to_score(score):.3f}] {text!r}  {[int(v) for v in box_bounding_rect(box)]}")

        if not recognized:
            frame_index += 1
            continue

        if overlay_infos:
            recognized, dropped_count, reocr_count = filter_overlay_boxes(recognized, frame, overlay_infos)
            if dropped_count or reocr_count:
                print(f"[overlay] 剔除浮层图文 {dropped_count} 块，二次识别 {reocr_count} 次")

        recognized, page_numbers = split_page_numbers(recognized, verbose=DEBUG_PRINT)
        text_rows = group_into_rows(recognized)
        text_lines = filter_noise_rows(text_rows, verbose=DEBUG_PRINT)
        if not text_lines:
            frame_index += 1
            continue

        english_text, chinese_text = split_bilingual_lines(text_lines)
        if page_numbers:
            # 页码留在结果里当校对依据：放在英文句前，格式 [465]
            english_text = f"[{' '.join(page_numbers)}] {english_text}".strip()
        if not english_text and not chinese_text:
            frame_index += 1
            continue

        frame_text = " ".join(t for t in (english_text, chinese_text) if t)
        if any(text_similarity(frame_text, old_text) >= TEXT_SIMILAR_THRESHOLD for old_text in recent_texts):
            frame_index += 1
            continue

        print(f"EN:{english_text}")
        print(f"CN:{chinese_text}")

        pending_frames.append((frame_time, english_text, chinese_text))
        recent_texts.append(frame_text)
        if len(recent_texts) > RECENT_TEXT_WINDOW:
            recent_texts.pop(0)

        if len(pending_frames) >= FRAMES_PER_FILE:
            save_text_chunk(pending_frames, OUTPUT_DIR, OUTPUT_PREFIX, part_index)
            part_index += 1
            pending_frames.clear()

        frame_index += 1

    if pending_frames:
        save_text_chunk(pending_frames, OUTPUT_DIR, OUTPUT_PREFIX, part_index)
    print("[done] 识别片段完成")


def main():
    video_path, output_dir = VIDEO_PATH, OUTPUT_DIR
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    if len(sys.argv) > 2:
        output_dir = sys.argv[2]

    if not os.path.isfile(video_path):
        print(f"[error] 找不到视频文件：{video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[error] 打不开视频文件：{video_path}")
        return
    try:
        # 允许命令行覆盖输出目录
        if output_dir != OUTPUT_DIR:
            globals()["OUTPUT_DIR"] = output_dir
        run_pipeline(cap)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
#（注：内容由AI生成）
