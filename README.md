# OpenCV 截图识别 Demo

这是一个 Windows 桌面版 OpenCV 截图识别 demo。

## 直接使用

1. 打开 `dist/OpenCV截图识别Demo.exe`。
2. 点击“截取模板”，主窗口会隐藏。
3. 在屏幕上拖拽框选要识别的目标，松开鼠标确认。
4. 点击“开始识别”，软件会截图并用刚才截取的模板进行识别。
5. “运行日志”会显示识别到、未识别到、相似度、缩放比例和结果图路径。

## 源码运行

```powershell
python -m pip install -r scripts/requirements-opencv-demo.txt
python scripts/opencv_screenshot_gui.py
```

## 说明

- `scripts/opencv_screenshot_gui.py` 是窗口界面。
- `scripts/opencv_screenshot_demo.py` 是截图、模板匹配和结果图绘制逻辑。
- `dist/OpenCV截图识别Demo.exe` 是已经打包好的 Windows 可执行文件。
