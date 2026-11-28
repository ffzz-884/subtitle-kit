# -*- coding: utf-8 -*-
"""bilingual_subtitle_extractor.py

从视频里提取「英文原句 + 中文翻译」对照字幕（抽帧 + 画面差分 + 整幅画面 OCR）。

流程：
1. 在识别时间范围内跳过片头片尾各若干秒，均匀抽 12 帧，逐像素取「最小边缘强度」，
   找出每帧都出现在同一位置的固定元素（台标 / 频道名 / 图标 / 半透明水印）；
2. 之后每帧把整幅画面送 OCR，不做任何裁剪，送之前把那几块固定元素涂成背景色；
3. 采样帧先做缩略灰度差分，画面没变就跳过；
4. 按行聚类 → 中英文分流合并 → 与最近几帧做文本相似度去重 → 攒够 N 帧写一个 txt。

运行：python bilingual_subtitle_extractor.py [视频路径] [输出目录]
输出目录规则：相对路径按「脚本所在目录」解析，绝对路径原样使用。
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

# ---- 采样与字幕筛选（最常改的几项）----
SAMPLE_INTERVAL_SEC = 8        # 每多少秒取一帧检测
REQUIRE_CHINESE = True          # True = 一行中文都读不到就不落地（应对中文淡入淡出）
DROP_PHONETIC_LINES = True      # True = 丢弃一对斜杠包住的音标行
# 中文行的取法：
#   "last"  = 只留最下面那行（繁体在上、简体在下时用这个）
#   "first" = 只留最上面那行（版式反过来时用这个）
#   "both"  = 两行都保留
CHINESE_ROW_PICK = "last"

# ---- 阈值与分片 ----
FRAME_DIFF_THRESHOLD = 2.0      # 缩略灰度平均差，超过才算画面变了
OCR_SCORE_THRESHOLD = 0.45      # 单框置信度下限
TEXT_SIMILAR_THRESHOLD = 0.85   # 与最近几帧文本的相似度，超过视为重复
FRAMES_PER_FILE = 100           # 每多少个识别帧写一个分片

# ---- 识别时间范围 ----
START_TIME = "00:00:00"         # 支持 mm:ss 或 hh:mm:ss
END_TIME = None                 # None 表示视频结尾

# ---- 固定文字（台标 / 水印）----
DETECT_STATIC_OVERLAY = True    # 检测固定文字，检测到就在 OCR 前涂掉
OVERLAY_SAMPLE_COUNT = 12       # 抽样多少帧比对
OVERLAY_SKIP_HEAD_SEC = 10      # 抽样时跳过片头多少秒（0 = 不跳）
OVERLAY_SKIP_TAIL_SEC = 10      # 抽样时跳过片尾多少秒（0 = 不跳）

# ---- 页码（序号），可能出现在任意一个角 ----
PAGE_NUMBER_CORNERS = (
    (0.00, 0.00, 0.16, 0.15),   # 左上
    (0.84, 0.00, 1.00, 0.15),   # 右上
    (0.00, 0.85, 0.16, 1.00),   # 左下
    (0.84, 0.85, 1.00, 1.00),   # 右下
)
PAGE_NUMBER_MAX_MISSES = 3      # 连续这么多帧认不到数字，就重新扫四个角

# ---- 调试 ----
WRITE_TIMESTAMP = False         # True = 每帧文本前加 [hh:mm:ss]
DEBUG_PRINT = False             # True = 打印每帧每框的识别明细
# ==================================================

# 中文行的取法，可选值；写错了会在启动时提示并按 last 处理
CHINESE_ROW_PICKS = ("last", "first", "both")


def resolve_chinese_row_pick():
    """把配置里的字符串转成小写并校验，不在白名单里就退回 last。"""
    pick = CHINESE_ROW_PICK.strip().lower()
    if pick not in CHINESE_ROW_PICKS:
        print(f"[warn] CHINESE_ROW_PICK 只能是 {' / '.join(CHINESE_ROW_PICKS)}，"
              f"当前是 {CHINESE_ROW_PICK!r}，按 last 处理")
        return "last"
    return pick

# ===================== 内部调参 =====================
OVERLAY_MIN_OCR_SCORE = 0.35    # 判定固定文字时，单框置信度下限
OVERLAY_ANALYZE_WIDTH = 640     # 算边缘时把画面缩到这个宽度，与源分辨率解耦
OVERLAY_EDGE_RATIO = 0.60       # 12 帧逐像素「最小边缘 / 平均边缘」的比值门槛
OVERLAY_MIN_AREA_PX = 60        # 分析图上小于这么多像素的块直接忽略
OVERLAY_MERGE_IOU = 0.3         # 两块重叠到这个比例就合并
OVERLAY_NEIGHBOR_PAD_X = 0.6    # 向左右各外扩自身宽度的这个比例，盖住旁边的图形图标
OVERLAY_NEIGHBOR_PAD_Y = 0.5    # 向上下各外扩自身高度的这个比例
OVERLAY_CORNER_ZONE_X = 0.30    # 固定文字中心落在左右这个比例的边带内，就算"贴角"
OVERLAY_CORNER_ZONE_Y = 0.25    # 上下边带同理
OVERLAY_PAD_PX = 6              # 涂的时候外扩，避免边缘残留

RECENT_TEXT_WINDOW = 6          # 去重时回看最近多少个已写入帧
# ==================================================

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

# 输出目录：相对路径按脚本所在目录解析，绝对路径原样使用
if not os.path.isabs(OUTPUT_DIR):
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), OUTPUT_DIR)

# 检测阶段长边固定缩到 1024：与源分辨率解耦，宽行不会被压得太扁
OCR_ENGINE = RapidOCR(params={"Det.limit_side_len": 1024, "Det.limit_type": "max"})
# 小块单独识别用：不让检测器把小图短边放大到 736，否则又慢又糊
OCR_ENGINE_SMALL = RapidOCR(params={"Det.limit_side_len": 736,
                                    "Det.limit_type": "max",
                                    "Global.max_side_len": 2000})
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


def box_center(box):
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    return sum(xs) / 4.0, sum(ys) / 4.0


def box_bounding_rect(box):
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    # 转成普通 float，后面拼日志、算比例都不会冒出 np.float32 的原始输出
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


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


_PHONETIC_LINE_PATTERN = re.compile(r"^\s*/[^/]+/\s*$")


def drop_phonetic_lines(lines):
    """音标行整行丢掉：被一对斜杠包住的那种。"""
    return [line for line in lines if not _PHONETIC_LINE_PATTERN.match(line.strip())]


def keep_chinese_rows(lines, pick):
    """繁简两行怎么留：last 只留最下面那行、first 只留最上面那行、both 都留。"""
    chinese_indexes = [i for i, line in enumerate(lines) if is_chinese_line(line)]
    if pick == "both" or len(chinese_indexes) <= 1:
        return lines
    keep_index = chinese_indexes[-1] if pick == "last" else chinese_indexes[0]
    return [line for i, line in enumerate(lines) if not is_chinese_line(line) or i == keep_index]


def crop_region(frame, ratios):
    """按比例裁一块，返回 (图, (x1, y1, x2, y2)) 像素坐标。"""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (int(width * ratios[0]), int(height * ratios[1]),
                      int(width * ratios[2]), int(height * ratios[3]))
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def read_page_number(frame, rect):
    """只认已经定位好的那一小块，读到 1~4 位数字就返回，读不到返回空串。"""
    x1, y1, x2, y2 = rect
    region = frame[y1:y2, x1:x2]
    if region.size == 0:
        return ""
    res = OCR_ENGINE_SMALL(region)
    for text in (res.txts or []):
        digits = re.findall(r"\d{1,4}", str(text))
        if digits:
            return digits[0]
    return ""


def locate_page_number_region(frame, overlay_rects):
    """第一次定位：四个角依次扫，哪个角读出数字就用哪个角，返回像素矩形。

    固定元素所在的那个角直接跳过，读数的置信度也要够高，避免把图标残影读成数字。
    """
    for corner in PAGE_NUMBER_CORNERS:
        region, rect = crop_region(frame, corner)
        corner_area = max(1, (rect[2] - rect[0]) * (rect[3] - rect[1]))
        for overlay_rect in overlay_rects:
            overlap = max(0, min(rect[2], overlay_rect[2]) - max(rect[0], overlay_rect[0])) * \
                      max(0, min(rect[3], overlay_rect[3]) - max(rect[1], overlay_rect[1]))
            if overlap / corner_area > 0.5:
                break
        else:
            res = OCR_ENGINE_SMALL(region)
            for text, score in zip(res.txts or [], res.scores or []):
                if to_score(score) >= 0.9 and re.findall(r"\d{1,4}", str(text)):
                    return rect
    return None


def drop_page_number_boxes(items, rect):
    """整帧结果里落在页码那块里的框剔掉，免得页码被写两遍。"""
    x1, y1, x2, y2 = rect
    kept = []
    for item in items:
        center_x, center_y = box_center(item[0])
        if x1 <= center_x <= x2 and y1 <= center_y <= y2:
            continue
        kept.append(item)
    return kept


def fill_rect(image, rect, pad=OVERLAY_PAD_PX):
    """把一块区域涂成它自身的背景主色（出现最多的颜色）。"""
    x1, y1, x2, y2 = [int(round(v)) for v in rect]
    height, width = image.shape[:2]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(width, x2 + pad), min(height, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return image
    flat_pixels = image[y1:y2, x1:x2].reshape(-1, 3).astype(np.int32)
    quantized = flat_pixels // 16
    packed_keys = (quantized[:, 0] << 12) + (quantized[:, 1] << 6) + quantized[:, 2]
    unique_keys, counts = np.unique(packed_keys, return_counts=True)
    color = tuple(np.round(
        flat_pixels[packed_keys == unique_keys[int(counts.argmax())]].mean(axis=0)
    ).astype(int))
    image[y1:y2, x1:x2] = color
    return image


def mask_overlay_regions(frame, overlay_rects):
    """送 OCR 之前把固定元素那块涂成背景色，等价于「这块不进 OCR」。"""
    for rect in overlay_rects:
        fill_rect(frame, rect)
    return frame


def sample_overlay_frame_indexes(cap, frame_start, frame_end):
    """按「跳过片头 N 秒、跳过片尾 N 秒、中间均匀取 N 帧」算出抽样帧号。"""
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or total_frames <= 1:
        return []

    range_end = min(total_frames, frame_end) if frame_end else total_frames
    range_start = max(0, min(frame_start, range_end - 1))
    start_sec, end_sec = range_start / fps, range_end / fps

    win_start = start_sec + max(0.0, OVERLAY_SKIP_HEAD_SEC)
    win_end = end_sec - max(0.0, OVERLAY_SKIP_TAIL_SEC)
    if win_end - win_start < 2.0:
        # 识别范围本来就很短，跳完只剩几秒，抽样会全挤在同一场景，不跳
        win_start, win_end = start_sec, end_sec
    if win_end <= win_start:
        win_start, win_end = start_sec, end_sec
    if win_end <= win_start:
        return []

    span = win_end - win_start
    indexes = []
    for i in range(OVERLAY_SAMPLE_COUNT):
        frame_idx = min(int((win_start + span * (i + 0.5) / OVERLAY_SAMPLE_COUNT) * fps),
                        total_frames - 1)
        frame_idx = max(0, frame_idx)
        if frame_idx not in indexes:
            indexes.append(frame_idx)
    return indexes


def merge_overlapping_rects(rects):
    """两块重叠面积超过较窄那块的这个比例，就并成一块。"""
    merged = [list(rect) for rect in rects]
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                a, b = merged[i], merged[j]
                overlap_w = min(a[2], b[2]) - max(a[0], b[0])
                overlap_h = min(a[3], b[3]) - max(a[1], b[1])
                if overlap_w <= 0 or overlap_h <= 0:
                    continue
                smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
                if smaller <= 0 or overlap_w * overlap_h / smaller < OVERLAY_MERGE_IOU:
                    continue
                a[0], a[1] = min(a[0], b[0]), min(a[1], b[1])
                a[2], a[3] = max(a[2], b[2]), max(a[3], b[3])
                merged.pop(j)
                changed = True
                break
            if changed:
                break
    return merged


def expand_overlay_rects(rects, frame_w, frame_h):
    """固定元素那块先往外扩半个身位，贴角的再扩到画面边缘——同角的图形图标一起盖住。"""
    expanded = []
    for rect in rects:
        x1, y1, x2, y2 = rect
        pad_x = (x2 - x1) * OVERLAY_NEIGHBOR_PAD_X
        pad_y = (y2 - y1) * OVERLAY_NEIGHBOR_PAD_Y
        x1, y1 = max(0.0, x1 - pad_x), max(0.0, y1 - pad_y)
        x2, y2 = min(float(frame_w), x2 + pad_x), min(float(frame_h), y2 + pad_y)

        center_x, center_y = (x1 + x2) / 2.0 / frame_w, (y1 + y2) / 2.0 / frame_h
        if center_x >= 1.0 - OVERLAY_CORNER_ZONE_X:
            x2 = float(frame_w)
        elif center_x <= OVERLAY_CORNER_ZONE_X:
            x1 = 0.0
        if center_y >= 1.0 - OVERLAY_CORNER_ZONE_Y:
            y2 = float(frame_h)
        elif center_y <= OVERLAY_CORNER_ZONE_Y:
            y1 = 0.0
        expanded.append([x1, y1, x2, y2])
    return expanded


def edge_magnitude(gray):
    """Sobel 边缘强度。"""
    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gradient_x, gradient_y)


def detect_static_overlay(cap, frame_start, frame_end=None, verbose=True):
    """抽样找固定元素（台标 / 频道名 / 图标 / 水印），返回要涂掉的矩形列表。

    判据只有一条：这块像素在「每一张」抽样帧里都被文字框盖住，并且 12 帧的边缘几乎不变
    —— 逐像素取最小边缘与平均边缘，比值 ≥ OVERLAY_EDGE_RATIO 才算固定元素。

    不看框怎么切（合并成一个、拆成两个都无所谓），也不看框中心落在哪，所以高分辨率下
    框变大、位置抖动都不会漏；而字幕每帧都换字，比值会掉到 0.3 以下，自然被排除。
    """
    indexes = sample_overlay_frame_indexes(cap, frame_start, frame_end)
    if len(indexes) < 2:
        print("[overlay] 可用抽样帧不足，跳过固定元素检测")
        return []

    analyze_size = None
    scale = 1.0
    coverage = None     # 每帧文字框的交集：这块像素在每帧都被文字盖住
    edge_min = None     # 12 帧逐像素最小边缘
    edge_sum = None
    used = 0
    last_frame_shape = (0, 0)

    for frame_idx in indexes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        last_frame_shape = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if analyze_size is None:
            scale = OVERLAY_ANALYZE_WIDTH / float(gray.shape[1])
            analyze_size = (OVERLAY_ANALYZE_WIDTH, int(round(gray.shape[0] * scale)))
        gray_small = cv2.resize(gray, analyze_size, interpolation=cv2.INTER_AREA)
        edge = edge_magnitude(gray_small)
        edge_min = edge if edge_min is None else np.minimum(edge_min, edge)
        edge_sum = edge if edge_sum is None else edge_sum + edge

        layer = np.zeros(gray_small.shape, np.uint8)
        for box, text, score in ocr_text_boxes(frame):
            if to_score(score) < OVERLAY_MIN_OCR_SCORE:
                continue
            if not re.sub(r"\s+", "", str(text)):
                continue
            x1, y1, x2, y2 = [int(round(v * scale)) for v in box_bounding_rect(box)]
            height, width = layer.shape[:2]
            x1, y1 = max(0, min(x1, width)), max(0, min(y1, height))
            x2, y2 = max(0, min(x2, width)), max(0, min(y2, height))
            if x2 > x1 and y2 > y1:
                layer[y1:y2, x1:x2] = 255
        coverage = layer if coverage is None else np.minimum(coverage, layer)
        used += 1

    if used < 2 or coverage is None or edge_min is None:
        return []

    mean_edge = edge_sum / float(used)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(coverage, 8)
    fixed_rects = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area < OVERLAY_MIN_AREA_PX:
            continue
        block = labels[y:y + h, x:x + w] == index
        block_min = float(edge_min[y:y + h, x:x + w][block].mean())
        block_mean = float(mean_edge[y:y + h, x:x + w][block].mean())
        if block_mean <= 0 or block_min / block_mean < OVERLAY_EDGE_RATIO:
            continue        # 这块每帧都在变（字幕），不是固定元素
        fixed_rects.append([x / scale, y / scale, (x + w) / scale, (y + h) / scale])

    frame_h, frame_w = last_frame_shape
    rects = merge_overlapping_rects(expand_overlay_rects(fixed_rects, frame_w, frame_h))

    if verbose:
        print(f"[overlay] 抽样 {used} 帧（需每帧都被文字框盖住），固定区域 {len(rects)} 处，"
              f"坐标：{[[int(v) for v in rect] for rect in rects]}")
    return rects


def cluster_boxes_into_lines(items):
    """把 OCR 的零散框拼成行：纵向重叠超过较矮那个框的一半，就算同一行。"""
    rows = []
    for item in sorted(items, key=lambda it: box_bounding_rect(it[0])[1]):
        if to_score(item[2]) < OCR_SCORE_THRESHOLD:
            continue
        rect = box_bounding_rect(item[0])
        for row in rows:
            other = row["rect"]
            overlap_y = min(rect[3], other[3]) - max(rect[1], other[1])
            if overlap_y < 0.5 * min(rect[3] - rect[1], other[3] - other[1]):
                continue
            row["items"].append(item)
            row["rect"] = [min(other[0], rect[0]), min(other[1], rect[1]),
                           max(other[2], rect[2]), max(other[3], rect[3])]
            break
        else:
            rows.append({"rect": list(rect), "items": [item]})

    # 行内只按左边缘排序：再按 y 排会被字母上下的升降部（g、p、t）打乱词序
    rows.sort(key=lambda row: row["rect"][1])
    text_lines = []
    for row in rows:
        ordered = sorted(row["items"], key=lambda it: box_bounding_rect(it[0])[0])
        text_lines.extend(str(it[1]).strip() for it in ordered)
    return text_lines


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

    overlay_rects = (
        detect_static_overlay(cap, start_frame, end_frame)
        if DETECT_STATIC_OVERLAY else []
    )

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_step = max(1, int(fps * SAMPLE_INTERVAL_SEC))

    frame_index = start_frame
    chinese_pick = resolve_chinese_row_pick()
    pending_frames = []             # [(帧时间, 英文, 中文)]
    recent_texts = []
    part_index = 1
    previous_thumb_gray = None
    page_region = None              # 页码在哪一角，定位一次后固定用这块
    page_misses = 0                 # 连续多少条落地的记录没读到序号
    page_disabled = False           # True = 认定这支片子没有序号，彻底不扫了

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

        if page_region is None and not page_disabled:
            page_region = locate_page_number_region(frame, overlay_rects)

        # 整幅画面直接送 OCR，不裁剪；固定元素那块先涂掉，等价于不进 OCR
        ocr_frame = mask_overlay_regions(frame.copy(), overlay_rects)
        recognized = ocr_text_boxes(ocr_frame)

        if DEBUG_PRINT:
            for box, text, score in recognized:
                print(f"    [{to_score(score):.3f}] {text!r}  {[int(v) for v in box_bounding_rect(box)]}")

        if not recognized:
            frame_index += 1
            continue

        if page_region is not None:
            recognized = drop_page_number_boxes(recognized, page_region)

        text_lines = cluster_boxes_into_lines(recognized)
        if DROP_PHONETIC_LINES:
            text_lines = drop_phonetic_lines(text_lines)
        text_lines = keep_chinese_rows(text_lines, chinese_pick)
        if not text_lines:
            frame_index += 1
            continue

        english_text, chinese_text = split_bilingual_lines(text_lines)
        if not english_text and not chinese_text:
            frame_index += 1
            continue

        # 中文整行都没淡入出来（英文独显期）→ 本帧不落地，等下一次采样
        if REQUIRE_CHINESE and not normalize_for_compare(chinese_text):
            print(f"[fade] {format_seconds(frame_time)} 中文未出，跳过本帧")
            frame_index += 1
            continue

        page_number = read_page_number(frame, page_region) if page_region else ""
        if page_number:
            english_text = f"{page_number}. {english_text}".strip()

        frame_text = " ".join(t for t in (english_text, chinese_text) if t)
        if any(text_similarity(frame_text, old_text) >= TEXT_SIMILAR_THRESHOLD for old_text in recent_texts):
            frame_index += 1
            continue

        print(f"EN:{english_text}")
        print(f"CN:{chinese_text}")

        pending_frames.append((frame_time, english_text, chinese_text))
        recent_texts.append(frame_text)

        # 以「落地的记录」为准：连续这么多条没有序号，就认定这支片子没有序号
        if not page_number and not page_disabled:
            page_misses += 1
            if page_misses >= PAGE_NUMBER_MAX_MISSES:
                page_disabled = True
                page_region = None
                print(f"[page] 连续 {page_misses} 条记录都没读到序号，停止识别序号")
        elif page_number:
            page_misses = 0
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
