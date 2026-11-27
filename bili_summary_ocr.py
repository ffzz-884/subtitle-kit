# -*- coding: utf-8 -*-
"""
B 站视频片尾双语总结页 OCR 提取脚本

流程：
1. bilibili_api 取视频标题、时长，并只下载视频轨（不要音频）。
2. 从倒数 8 秒起逐秒往回扫到倒数第 3 秒，找到序号从 1 开始的总结首页。
3. 首页之后每秒一帧：先读底部页码（自适应记录页码框，后续只裁这块识别）；
   页码不变 => 同一页，跳过整页识别；页码变化 => 新页，整页 OCR 一次。
4. 末页（x == y）读完即停；页码消失兜底停止。
5. 解析“序号 + 英文 + 中文”，按页写入 TXT，文件名 = 标题_BV号。
"""

import os
import re
import asyncio
import subprocess

import cv2
import requests

from bilibili_api import Credential, HEADERS
from bilibili_api.video import Video
from rapidocr import RapidOCR

# ============ 配置区 ============
BVIDS = [
    "BV1wsWo6dEps"
    # "BVxxxxxxxxxx",
]

SESSDATA = ""  # 如需高清/权限内容，填自己的 SESSDATA；留空则匿名

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
FRAME_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp_frames")

SCAN_START_FROM_END_SEC = 8.0        # 扫描起点：距结尾几秒
SCAN_LATER_LIMIT_FROM_END_SEC = 3.0  # 第一段往结尾方向走到的尾端边界（距结尾几秒）
SCAN_EARLY_LIMIT_FROM_END_SEC = 15.0 # 第二段往更早方向扫到的头端边界（距结尾几秒）
FRAME_INTERVAL_SEC = 1.0   # 抽帧间隔（秒）

PAGE_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")          # 页码 1/3
ITEM_RE = re.compile(r"^\s*(\d+)\s*[\.、)]\s*(.+?)\s*$")    # 条目 1. Xxxx
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# ================================

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FRAME_DIR, exist_ok=True)

OCR = RapidOCR()


# ---------- 下载 ----------
def _unwrap(resp: dict) -> dict:
    """兼容外层 {code, data} 包裹：有 data 就取 data，否则原样返回。"""
    if isinstance(resp, dict) and isinstance(resp.get("data"), dict):
        return resp["data"]
    return resp


async def fetch_video(bvid: str):
    """返回 (title, duration_sec, 本地视频路径)，只取视频轨。"""
    credential = Credential(sessdata=SESSDATA or None)
    v = Video(bvid=bvid, credential=credential)

    info = _unwrap(await v.get_info())
    title = info["title"]
    duration = float(info["duration"])

    play = _unwrap(await v.get_download_url(page_index=0))
    if "dash" in play and play["dash"].get("video"):
        # DASH：选码率最高的视频轨（视频轨本身不含音频）
        vstream = max(play["dash"]["video"], key=lambda x: x.get("bandwidth", 0))
        vurl = vstream.get("baseUrl") or vstream.get("base_url")
    else:
        # 合流 mp4/flv：取唯一地址，抽帧时不读音频即可
        vurl = play["durl"][0].get("url")

    headers = dict(HEADERS)
    headers["Referer"] = f"https://www.bilibili.com/video/{bvid}"
    cookies = credential.get_cookies()

    resp = requests.get(vurl, headers=headers, cookies=cookies, stream=True)
    resp.raise_for_status()

    local_path = os.path.join(FRAME_DIR, f"{bvid}.m4s")
    with open(local_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 256):
            if chunk:
                f.write(chunk)
    return title, duration, local_path


# ---------- 抽帧 ----------
def grab_frame(video_path: str, t: float) -> "cv2.Mat":
    """用 FFmpeg 在第 t 秒抽一帧，返回 BGR 图像。"""
    png = os.path.join(FRAME_DIR, "frame.png")
    cmd = [
        "ffmpeg", "-y", "-ss", f"{t:.2f}", "-i", video_path,
        "-frames:v", "1", "-q:v", "2", png,
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    img = cv2.imread(png)
    return img


# ---------- OCR ----------
def ocr_image(img) -> list:
    """返回文本块列表: dict(box, text, score, x1,y1,x2,y2,cy)。"""
    if img is None:
        return []
    out = OCR(img)
    blocks = []
    if out is None or not out.txts:
        return blocks
    for box, text, score in zip(out.boxes, out.txts, out.scores):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        blocks.append({
            "text": text.strip(),
            "score": score,
            "x1": min(xs), "x2": max(xs),
            "y1": min(ys), "y2": max(ys),
            "cy": (min(ys) + max(ys)) / 2,
        })
    return blocks


def cluster_rows(blocks: list) -> list:
    """按纵向坐标把文本块聚成一行，行内从左到右排序。"""
    blocks = sorted(blocks, key=lambda b: b["cy"])
    rows = []
    row_hists = []
    for b in blocks:
        placed = False
        for row in rows:
            if abs(b["cy"] - row["cy"]) <= max(12, row["height"] * 0.6):
                row["blocks"].append(b)
                row["cy"] = (row["cy"] + b["cy"]) / 2
                row["height"] = max(row["height"], b["y2"] - b["y1"])
                placed = True
                break
        if not placed:
            rows.append({"cy": b["cy"], "height": b["y2"] - b["y1"], "blocks": [b]})
    for row in rows:
        row["blocks"].sort(key=lambda x: x["x1"])
        row["text"] = " ".join(x["text"] for x in row["blocks"])
    rows.sort(key=lambda r: r["cy"])
    return rows


# ---------- 页码 ----------
def match_page(blocks: list):
    """在文本块里找页码，返回 (cur, total, box) 或 None。box=(x1,y1,x2,y2)。"""
    for b in blocks:
        m = PAGE_RE.match(b["text"])
        if m:
            box = (b["x1"], b["y1"], b["x2"], b["y2"])
            return int(m.group(1)), int(m.group(2)), box
    return None


def read_page_cached(img, cached_box):
    """优先只裁缓存页码框识别；框内没匹配到则全图重找并返回新框。"""
    h, w = img.shape[:2]
    if cached_box is not None:
        x1, y1, x2, y2 = (int(v) for v in cached_box)
        pad = 10
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = img[y1:y2, x1:x2]
        hit = match_page(ocr_image(crop))
        if hit:
            return hit
    # 回退：全图找一次页码
    hit = match_page(ocr_image(img))
    return hit


# ---------- 正文解析 ----------
def parse_items(blocks: list) -> list:
    """正向选取：只保留“序号开头的英文行 + 紧邻下方中文行”的条目，其余一律不纳入。"""
    items = []
    pending_zh = False
    for row in cluster_rows(blocks):
        text = row["text"].strip()
        if not text:
            continue
        m = ITEM_RE.match(text)
        if m:
            items.append({"no": int(m.group(1)), "en": m.group(2), "zh": ""})
            pending_zh = True
        elif pending_zh and CJK_RE.search(text):
            items[-1]["zh"] = text
            pending_zh = False
    return items


# ---------- 单视频处理 ----------
async def process_one(bvid: str):
    title, duration, video_path = await fetch_video(bvid)
    print(f"[{bvid}] 《{title}》 时长 {duration:.0f}s")

    cached_page_box = None
    first_t = None

    def inspect(back: float):
        """返回 (类别, 页码框)：first=序号1首页, later=大序号后续页, none=无页码。"""
        t = duration - back
        blocks = ocr_image(grab_frame(video_path, t))
        page = match_page(blocks)
        if not page:
            return "none", None
        items = parse_items(blocks)
        if items and items[0]["no"] == 1:
            return "first", page[2]
        return "later", page[2]

    # 第一段：从起点往结尾方向扫（倒数 8 -> 3 秒）
    back = SCAN_START_FROM_END_SEC
    while back >= SCAN_LATER_LIMIT_FROM_END_SEC - 1e-6:
        cls, box = inspect(back)
        if box:
            cached_page_box = box
        if cls == "first":
            first_t = duration - back
            break
        if cls == "later":
            break  # 看到后续大序号，转第二段往更早找首页
        back -= FRAME_INTERVAL_SEC

    # 第二段：折返往更早方向扫（倒数 9 -> 15 秒）
    if first_t is None:
        back = SCAN_START_FROM_END_SEC + FRAME_INTERVAL_SEC
        while back <= SCAN_EARLY_LIMIT_FROM_END_SEC + 1e-6:
            cls, box = inspect(back)
            if box:
                cached_page_box = box
            if cls == "first":
                first_t = duration - back
                break
            back += FRAME_INTERVAL_SEC

    if first_t is None:
        print(f"[{bvid}] 未找到总结首页，跳过。")
        return

    # 2) 正文阶段：逐秒读页码，页码变了才整页 OCR
    pages = []  # [(page_str, items)]
    last_page_str = None
    t = first_t
    while t <= duration + 1e-6:
        img = grab_frame(video_path, t)
        hit = read_page_cached(img, cached_page_box)
        if not hit:
            break  # 页码消失，兜底停止
        cur, total, box = hit
        cached_page_box = box
        page_str = f"{cur}/{total}"

        if page_str != last_page_str:
            items = parse_items(ocr_image(img))
            pages.append((page_str, items))
            last_page_str = page_str
            if cur == total:  # 末页读完即停
                break
        t += FRAME_INTERVAL_SEC

    write_txt(bvid, title, pages)
    print(f"[{bvid}] 完成，共 {len(pages)} 页。")


def safe_name(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", name).strip()


def write_txt(bvid: str, title: str, pages: list):
    lines = []
    for _, items in pages:
        for it in items:
            lines.append(f"{it['no']}. {it['en']}")
            if it["zh"]:
                lines.append(it["zh"])
    out_path = os.path.join(OUT_DIR, f"{safe_name(title)}_{bvid}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[{bvid}] 已保存：{out_path}")


async def main():
    if not BVIDS:
        print("请先在配置区 BVIDS 填入 BV 号。")
        return
    for bvid in BVIDS:
        try:
            await process_one(bvid.strip())
        except Exception as e:
            print(f"[{bvid}] 处理失败：{e}")


if __name__ == "__main__":
    asyncio.run(main())
#（注：内容由AI生成）
