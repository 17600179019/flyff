"""
简单的 OpenCV 截图识别 demo。

安装依赖：
    python -m pip install -r scripts/requirements-opencv-demo.txt

直接运行可看到“识别到”的日志：
    python scripts/opencv_screenshot_demo.py

传入自己的模板图进行识别：
    python scripts/opencv_screenshot_demo.py --template target.png
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

try:
    import cv2
    import numpy as np
    from PIL import ImageGrab
except ImportError as exc:
    print("缺少运行依赖，请先执行：python -m pip install -r scripts/requirements-opencv-demo.txt")
    print(f"原始错误：{exc}")
    sys.exit(1)


def build_logger() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("opencv-demo")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="截图后使用 OpenCV 模板匹配进行识别")
    parser.add_argument("--template", help="目标模板图片路径；不传则自动进入 demo 模式")
    parser.add_argument("--threshold", type=float, default=0.85, help="识别阈值，默认 0.85")
    parser.add_argument("--delay", type=float, default=1.0, help="截图前等待秒数，默认 1 秒")
    parser.add_argument("--template-size", type=int, default=160, help="demo 模式自动裁剪的模板大小")
    parser.add_argument("--output-dir", default="opencv_demo_output", help="截图和识别结果输出目录")
    parser.add_argument("--no-pause", action="store_true", help="exe 模式结束后不等待按回车")
    return parser.parse_args()


def capture_screen(delay: float, logger: logging.Logger) -> np.ndarray:
    if delay > 0:
        logger.info("截图前等待 %.1f 秒，请把要识别的内容放到屏幕上", delay)
        time.sleep(delay)

    logger.info("开始截图")
    try:
        image = ImageGrab.grab(all_screens=True)
    except TypeError:
        image = ImageGrab.grab()

    screen_rgb = np.array(image.convert("RGB"))
    logger.info("截图完成，尺寸：%sx%s", screen_rgb.shape[1], screen_rgb.shape[0])
    return screen_rgb


def save_rgb_image(path: Path, image_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    write_bgr_image(path, image_bgr)


def write_bgr_image(path: Path, image_bgr: np.ndarray) -> None:
    suffix = path.suffix if path.suffix else ".png"
    success, data = cv2.imencode(suffix, image_bgr)
    if not success:
        raise RuntimeError(f"图片写入失败：{path}")
    data.tofile(str(path))


def load_template(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"模板图片不存在：{path}")

    raw = np.fromfile(str(path), dtype=np.uint8)
    image_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"模板图片读取失败：{path}")

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


@dataclass(frozen=True)
class MatchResult:
    matched: bool
    score: float
    box: tuple[int, int, int, int]
    scale: float
    method: str


def make_demo_template(screen_rgb: np.ndarray, template_size: int, output_dir: Path, logger: logging.Logger) -> np.ndarray:
    height, width = screen_rgb.shape[:2]
    size = max(40, min(template_size, width, height))
    gray = cv2.cvtColor(screen_rgb, cv2.COLOR_RGB2GRAY)

    # demo 模式会找一块纹理较明显的区域，避免纯色区域导致模板匹配结果不稳定。
    best_score = -1.0
    best_box = ((width - size) // 2, (height - size) // 2, size, size)
    step = max(20, size // 2)
    for y in range(0, max(1, height - size + 1), step):
        for x in range(0, max(1, width - size + 1), step):
            patch = gray[y : y + size, x : x + size]
            score = float(cv2.Laplacian(patch, cv2.CV_64F).var())
            if score > best_score:
                best_score = score
                best_box = (x, y, size, size)

    x, y, w, h = best_box
    template_rgb = screen_rgb[y : y + h, x : x + w]
    template_path = output_dir / "demo_template.png"
    save_rgb_image(template_path, template_rgb)
    logger.info("demo 模式已自动生成模板：%s", template_path.resolve())
    logger.info("模板位置：x=%s, y=%s, w=%s, h=%s, 纹理分数=%.2f", x, y, w, h, best_score)
    return template_rgb


def build_scale_values(template_width: int, template_height: int) -> list[float]:
    max_side = max(template_width, template_height)
    if max_side <= 80:
        start, stop, step = 0.50, 2.00, 0.05
    elif max_side <= 220:
        start, stop, step = 0.60, 1.50, 0.05
    else:
        start, stop, step = 0.75, 1.25, 0.05

    values: list[float] = []
    current = start
    while current <= stop + 0.001:
        values.append(round(current, 2))
        current += step

    if 1.0 not in values:
        values.append(1.0)
    return sorted(set(values))


def match_template_with_details(screen_rgb: np.ndarray, template_rgb: np.ndarray, threshold: float) -> MatchResult:
    screen_gray = cv2.cvtColor(screen_rgb, cv2.COLOR_RGB2GRAY)
    template_gray = cv2.cvtColor(template_rgb, cv2.COLOR_RGB2GRAY)
    template_height, template_width = template_gray.shape[:2]
    screen_height, screen_width = screen_gray.shape[:2]

    if template_width > screen_width or template_height > screen_height:
        return MatchResult(False, 0.0, (0, 0, template_width, template_height), 1.0, "模板大于截图")

    use_sqdiff = float(np.std(template_gray)) < 1.0
    best_score = -1.0
    best_box = (0, 0, template_width, template_height)
    best_scale = 1.0
    best_method = "平方差" if use_sqdiff else "相关系数"
    checked_sizes: set[tuple[int, int]] = set()

    for scale in build_scale_values(template_width, template_height):
        resized_width = max(8, int(template_width * scale))
        resized_height = max(8, int(template_height * scale))
        if resized_width > screen_width or resized_height > screen_height:
            continue

        size_key = (resized_width, resized_height)
        if size_key in checked_sizes:
            continue
        checked_sizes.add(size_key)

        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized_template = cv2.resize(template_gray, size_key, interpolation=interpolation)

        if use_sqdiff:
            result = cv2.matchTemplate(screen_gray, resized_template, cv2.TM_SQDIFF_NORMED)
            min_value, _, min_location, _ = cv2.minMaxLoc(result)
            score = 1.0 - float(min_value)
            x, y = min_location
        else:
            result = cv2.matchTemplate(screen_gray, resized_template, cv2.TM_CCOEFF_NORMED)
            _, max_value, _, max_location = cv2.minMaxLoc(result)
            score = float(max_value)
            x, y = max_location

        if score > best_score:
            best_score = score
            best_box = (x, y, resized_width, resized_height)
            best_scale = scale

    if best_score < 0:
        return MatchResult(False, 0.0, best_box, best_scale, best_method)

    return MatchResult(best_score >= threshold, best_score, best_box, best_scale, best_method)


def match_template(screen_rgb: np.ndarray, template_rgb: np.ndarray, threshold: float) -> tuple[bool, float, tuple[int, int, int, int]]:
    result = match_template_with_details(screen_rgb, template_rgb, threshold)
    return result.matched, result.score, result.box


def draw_result(
    screen_rgb: np.ndarray,
    matched: bool,
    score: float,
    box: tuple[int, int, int, int],
    threshold: float,
    output_dir: Path,
) -> Path:
    x, y, w, h = box
    result_bgr = cv2.cvtColor(screen_rgb, cv2.COLOR_RGB2BGR)
    color = (0, 220, 0) if matched else (0, 0, 255)
    label = f"{'found' if matched else 'not found'} score={score:.3f} threshold={threshold:.3f}"

    if w > 0 and h > 0:
        cv2.rectangle(result_bgr, (x, y), (x + w, y + h), color, 3)

    cv2.putText(result_bgr, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
    result_path = output_dir / "result.png"
    write_bgr_image(result_path, result_bgr)
    return result_path


def main() -> int:
    args = parse_args()
    logger = build_logger()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("OpenCV 截图识别 demo 启动")
    screen_rgb = capture_screen(args.delay, logger)
    screenshot_path = output_dir / f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    save_rgb_image(screenshot_path, screen_rgb)
    logger.info("截图已保存：%s", screenshot_path.resolve())

    try:
        if args.template:
            template_rgb = load_template(Path(args.template))
            logger.info("已加载模板：%s", Path(args.template).resolve())
        else:
            logger.info("未传入模板图片，自动进入 demo 模式")
            template_rgb = make_demo_template(screen_rgb, args.template_size, output_dir, logger)

        logger.info("识别中，阈值：%.3f", args.threshold)
        matched, score, box = match_template(screen_rgb, template_rgb, args.threshold)
        result_path = draw_result(screen_rgb, matched, score, box, args.threshold, output_dir)

        if matched:
            x, y, w, h = box
            logger.info("识别到目标：相似度=%.3f，位置=(x=%s, y=%s)，大小=%sx%s", score, x, y, w, h)
        else:
            logger.info("未识别到目标：最高相似度=%.3f，阈值=%.3f", score, args.threshold)

        logger.info("识别结果图已保存：%s", result_path.resolve())
        logger.info("demo 结束")
        pause_when_running_as_exe(args)
        return 0
    except Exception as exc:
        logger.exception("识别过程出错：%s", exc)
        pause_when_running_as_exe(args)
        return 1


def pause_when_running_as_exe(args: argparse.Namespace) -> None:
    if getattr(sys, "frozen", False) and not args.no_pause:
        input("按回车退出...")


if __name__ == "__main__":
    raise SystemExit(main())
