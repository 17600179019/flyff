"""
OpenCV 截图识别桌面版。

这个文件使用 Tkinter 做一个简单窗口，方便普通用户点击运行。
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path
from tkinter import BooleanVar, Canvas, StringVar, Text, Tk, Toplevel, filedialog, messagebox
from tkinter import ttk

import numpy as np
from PIL import Image, ImageGrab, ImageTk

from opencv_screenshot_demo import (
    capture_screen,
    draw_result,
    match_template_with_details,
    save_rgb_image,
)


class WindowLogger:
    def __init__(self, app: "OpenCvScreenshotApp") -> None:
        self.app = app

    def info(self, message: str, *args: object) -> None:
        self.app.log(message % args if args else message)

    def exception(self, message: str, *args: object) -> None:
        self.app.log("错误：" + (message % args if args else message))
        self.app.log(traceback.format_exc())


class TemplateCaptureWindow:
    def __init__(self, parent: Tk, screenshot: Image.Image) -> None:
        self.parent = parent
        self.screenshot = screenshot
        self.result: Image.Image | None = None
        self.start_x = 0
        self.start_y = 0
        self.rect_id: int | None = None

        width, height = screenshot.size
        self.window = Toplevel(parent)
        self.window.title("截取模板")
        self.window.overrideredirect(True)
        self.window.attributes("-topmost", True)
        self.window.geometry(f"{width}x{height}+0+0")
        self.window.configure(cursor="crosshair")

        self.canvas = Canvas(self.window, width=width, height=height, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.photo = ImageTk.PhotoImage(screenshot)
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.canvas.create_rectangle(0, 0, width, 42, fill="#111111", outline="")
        self.canvas.create_text(
            16,
            21,
            anchor="w",
            text="拖拽框选要识别的模板区域，松开鼠标确认，按 Esc 取消",
            fill="#ffffff",
            font=("Microsoft YaHei UI", 12, "bold"),
        )

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.window.bind("<Escape>", self.cancel)
        self.window.focus_force()

    def wait(self) -> Image.Image | None:
        self.window.grab_set()
        self.parent.wait_window(self.window)
        return self.result

    def on_press(self, event) -> None:
        self.start_x = event.x
        self.start_y = event.y
        if self.rect_id is not None:
            self.canvas.delete(self.rect_id)
        self.rect_id = self.canvas.create_rectangle(
            self.start_x,
            self.start_y,
            self.start_x,
            self.start_y,
            outline="#00e676",
            width=3,
        )

    def on_drag(self, event) -> None:
        if self.rect_id is not None:
            self.canvas.coords(self.rect_id, self.start_x, self.start_y, event.x, event.y)

    def on_release(self, event) -> None:
        x1, x2 = sorted((self.start_x, event.x))
        y1, y2 = sorted((self.start_y, event.y))
        width, height = self.screenshot.size
        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))

        if x2 - x1 < 5 or y2 - y1 < 5:
            self.cancel()
            return

        self.result = self.screenshot.crop((x1, y1, x2, y2))
        self.window.destroy()

    def cancel(self, _event=None) -> None:
        self.result = None
        self.window.destroy()


class OpenCvScreenshotApp:
    def __init__(self) -> None:
        self.root = Tk()
        self.root.title("OpenCV 截图识别 Demo")
        self.root.geometry("920x680")
        self.root.minsize(820, 560)

        self.template_status = StringVar(value="尚未截取模板")
        self.output_dir = StringVar(value=str(self.default_output_dir()))
        self.threshold = StringVar(value="0.85")
        self.delay = StringVar(value="1.0")
        self.minimize_before_capture = BooleanVar(value=True)
        self.status_text = StringVar(value="等待开始")

        self.logger = WindowLogger(self)
        self.template_rgb: np.ndarray | None = None
        self.template_preview_image: ImageTk.PhotoImage | None = None
        self.preview_image: ImageTk.PhotoImage | None = None
        self.last_result_path: Path | None = None
        self.ui_queue: queue.Queue[tuple[str, object]] = queue.Queue()

        self.build_ui()
        self.root.after(80, self.consume_ui_queue)

    def default_output_dir(self) -> Path:
        if getattr(sys, "frozen", False):
            return Path(sys.executable).resolve().parent / "opencv_demo_output"
        return Path.cwd() / "opencv_demo_output"

    def build_ui(self) -> None:
        root_frame = ttk.Frame(self.root, padding=14)
        root_frame.pack(fill="both", expand=True)

        title = ttk.Label(root_frame, text="OpenCV 截图识别 Demo", font=("Microsoft YaHei UI", 16, "bold"))
        title.pack(anchor="w")

        control_frame = ttk.LabelFrame(root_frame, text="识别设置", padding=12)
        control_frame.pack(fill="x", pady=(12, 10))
        control_frame.columnconfigure(1, weight=1)

        ttk.Label(control_frame, text="识别模板").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Label(control_frame, textvariable=self.template_status, anchor="w").grid(row=0, column=1, sticky="ew", pady=4)
        ttk.Button(control_frame, text="截取模板", command=self.capture_template).grid(row=0, column=2, padx=(8, 0), pady=4)

        ttk.Label(control_frame, text="输出目录").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Entry(control_frame, textvariable=self.output_dir).grid(row=1, column=1, sticky="ew", pady=4)
        ttk.Button(control_frame, text="选择目录", command=self.choose_output_dir).grid(row=1, column=2, padx=(8, 0), pady=4)

        number_frame = ttk.Frame(control_frame)
        number_frame.grid(row=2, column=1, sticky="w", pady=6)
        ttk.Label(control_frame, text="参数").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=6)
        ttk.Label(number_frame, text="阈值").pack(side="left")
        ttk.Spinbox(number_frame, from_=0.1, to=1.5, increment=0.01, width=8, textvariable=self.threshold).pack(
            side="left", padx=(6, 16)
        )
        ttk.Label(number_frame, text="截图延迟秒").pack(side="left")
        ttk.Spinbox(number_frame, from_=0.0, to=10.0, increment=0.5, width=8, textvariable=self.delay).pack(
            side="left", padx=(6, 16)
        )
        ttk.Checkbutton(number_frame, text="截图前最小化窗口", variable=self.minimize_before_capture).pack(side="left")

        button_frame = ttk.Frame(root_frame)
        button_frame.pack(fill="x", pady=(0, 10))
        self.start_button = ttk.Button(button_frame, text="开始识别", command=self.start_recognition)
        self.start_button.pack(side="left")
        ttk.Button(button_frame, text="清空日志", command=self.clear_logs).pack(side="left", padx=(8, 0))
        ttk.Button(button_frame, text="打开结果图", command=self.open_result).pack(side="left", padx=(8, 0))
        ttk.Button(button_frame, text="打开输出目录", command=self.open_output_dir).pack(side="left", padx=(8, 0))
        ttk.Label(button_frame, textvariable=self.status_text, font=("Microsoft YaHei UI", 11, "bold")).pack(
            side="right"
        )

        body = ttk.PanedWindow(root_frame, orient="horizontal")
        body.pack(fill="both", expand=True)

        preview_frame = ttk.LabelFrame(body, text="结果预览", padding=10)
        self.preview_label = ttk.Label(preview_frame, text="识别完成后这里会显示结果图", anchor="center")
        self.preview_label.pack(fill="both", expand=True)
        body.add(preview_frame, weight=2)

        log_frame = ttk.LabelFrame(body, text="运行日志", padding=10)
        self.log_text = Text(log_frame, height=20, wrap="word")
        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        body.add(log_frame, weight=3)

        self.log("软件已启动。请先点击“截取模板”，框选要识别的目标。")

    def capture_template(self) -> None:
        self.log("准备截取模板，主窗口将暂时隐藏")
        selected_image: Image.Image | None = None

        try:
            self.root.withdraw()
            self.root.update_idletasks()
            time.sleep(0.25)

            try:
                screenshot = ImageGrab.grab(all_screens=True).convert("RGB")
            except TypeError:
                screenshot = ImageGrab.grab().convert("RGB")

            selector = TemplateCaptureWindow(self.root, screenshot)
            selected_image = selector.wait()
        except Exception as exc:
            self.logger.exception(str(exc))
            messagebox.showerror("截取模板失败", str(exc))
        finally:
            self.root.deiconify()
            self.root.lift()
            self.root.focus_force()

        if selected_image is None:
            self.log("已取消截取模板")
            return

        self.template_rgb = np.array(selected_image.convert("RGB"))
        height, width = self.template_rgb.shape[:2]
        self.template_status.set(f"已截取模板：{width}x{height}")
        self.status_text.set("模板已截取")

        output_dir = Path(self.output_dir.get()).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        template_path = output_dir / "manual_template.png"
        save_rgb_image(template_path, self.template_rgb)
        self.log(f"模板已截取：{width}x{height}")
        self.log(f"模板已保存：{template_path.resolve()}")

    def choose_output_dir(self) -> None:
        path = filedialog.askdirectory(title="选择输出目录")
        if path:
            self.output_dir.set(path)

    def clear_logs(self) -> None:
        self.log_text.delete("1.0", "end")

    def start_recognition(self) -> None:
        try:
            threshold = float(self.threshold.get())
            delay = float(self.delay.get())
        except ValueError:
            messagebox.showerror("参数错误", "阈值和截图延迟必须是数字")
            return

        if self.template_rgb is None:
            messagebox.showinfo("提示", "请先点击“截取模板”，框选要识别的目标")
            return

        template_rgb = self.template_rgb.copy()
        output_dir_text = self.output_dir.get().strip()
        minimize_before_capture = self.minimize_before_capture.get()

        self.start_button.configure(state="disabled")
        self.status_text.set("识别中...")
        self.log("开始新的识别任务")

        worker = threading.Thread(
            target=self.run_recognition,
            args=(threshold, delay, template_rgb, output_dir_text, minimize_before_capture),
            daemon=True,
        )
        worker.start()

    def run_recognition(
        self,
        threshold: float,
        delay: float,
        template_rgb: np.ndarray,
        output_dir_text: str,
        minimize_before_capture: bool,
    ) -> None:
        output_dir = Path(output_dir_text).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        should_restore = False

        try:
            if minimize_before_capture:
                should_restore = True
                self.log("截图前最小化窗口")
                self.run_on_ui_thread_and_wait(lambda: self.root.iconify())
                time.sleep(0.25)

            screen_rgb = capture_screen(delay, self.logger)
            screenshot_path = output_dir / f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
            save_rgb_image(screenshot_path, screen_rgb)
            self.log(f"截图已保存：{screenshot_path.resolve()}")

            template_path = output_dir / "manual_template.png"
            save_rgb_image(template_path, template_rgb)
            self.log(f"使用手动截取模板：{template_path.resolve()}")

            self.log(f"识别中，阈值：{threshold:.3f}")
            match_result = match_template_with_details(screen_rgb, template_rgb, threshold)
            matched = match_result.matched
            score = match_result.score
            box = match_result.box
            result_path = draw_result(screen_rgb, matched, score, box, threshold, output_dir)
            self.last_result_path = result_path
            self.log(f"最佳匹配：相似度={score:.3f}，缩放={match_result.scale:.2f}，方法={match_result.method}")

            if matched:
                x, y, w, h = box
                self.log(f"识别到目标：相似度={score:.3f}，位置=(x={x}, y={y})，大小={w}x{h}")
                self.set_status("识别到目标")
            else:
                self.log(f"未识别到目标：最高相似度={score:.3f}，阈值={threshold:.3f}")
                self.set_status("未识别到目标")

            self.log(f"识别结果图已保存：{result_path.resolve()}")
            self.show_preview(result_path)
        except Exception as exc:
            self.logger.exception(str(exc))
            self.set_status("识别出错")
            self.show_error(str(exc))
        finally:
            if should_restore:
                self.run_on_ui_thread_and_wait(lambda: (self.root.deiconify(), self.root.lift()))
            self.enable_start_button()

    def open_result(self) -> None:
        if not self.last_result_path or not self.last_result_path.exists():
            messagebox.showinfo("提示", "还没有结果图，请先开始识别")
            return
        os.startfile(self.last_result_path)

    def open_output_dir(self) -> None:
        output_dir = Path(self.output_dir.get()).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        os.startfile(output_dir)

    def log(self, message: str) -> None:
        self.ui_queue.put(("log", message))

    def set_status(self, message: str) -> None:
        self.ui_queue.put(("status", message))

    def show_error(self, message: str) -> None:
        self.ui_queue.put(("error", message))

    def show_preview(self, path: Path) -> None:
        self.ui_queue.put(("preview", path))

    def enable_start_button(self) -> None:
        self.ui_queue.put(("enable_start", None))

    def consume_ui_queue(self) -> None:
        while True:
            try:
                action, value = self.ui_queue.get_nowait()
            except queue.Empty:
                break

            if action == "log":
                self.log_text.insert("end", f"{time.strftime('%H:%M:%S')} {value}\n")
                self.log_text.see("end")
            elif action == "status":
                self.status_text.set(str(value))
            elif action == "error":
                messagebox.showerror("识别出错", str(value))
            elif action == "preview":
                self.update_preview(Path(value))
            elif action == "enable_start":
                self.start_button.configure(state="normal")

        self.root.after(80, self.consume_ui_queue)

    def update_preview(self, path: Path) -> None:
        image = Image.open(path)
        image.thumbnail((380, 420))
        self.preview_image = ImageTk.PhotoImage(image)
        self.preview_label.configure(image=self.preview_image, text="")

    def run_on_ui_thread_and_wait(self, callback) -> None:
        done = threading.Event()

        def wrapped() -> None:
            try:
                callback()
            finally:
                done.set()

        self.root.after(0, wrapped)
        done.wait(timeout=2)

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    app = OpenCvScreenshotApp()
    if "--self-test" in sys.argv:
        app.root.update_idletasks()
        app.root.destroy()
        return
    app.run()


if __name__ == "__main__":
    main()
