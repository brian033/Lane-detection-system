import sys
import cv2
import numpy as np
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QLabel, QPushButton, QSlider, QFileDialog, QGroupBox, QGridLayout, QSizePolicy, QProgressBar)
from PySide6.QtCore import Qt, QThread, Signal, QMutex
from PySide6.QtGui import QImage, QPixmap

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

import config
from src.detectors.hough import HoughLaneDetector
from src.analysis import calculate_lane_center, calculate_deviation
from src.visualization import draw_overlay

# --- Analysis Thread for Pre-calculation ---
class AnalysisThread(QThread):
    analysis_complete_signal = Signal(list)
    progress_signal = Signal(int)

    def __init__(self, video_path, params):
        super().__init__()
        self.video_path = video_path
        self.params = params
        self.detector = HoughLaneDetector()

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        deviations = []
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Detect (Fast, no intermediate generation needed really, but using same method)
            left_line, right_line, _ = self.detector.detect(frame, self.params)

            # Analyze
            lane_center = calculate_lane_center(left_line, right_line, height)
            deviation = calculate_deviation(lane_center, width)

            # Handle None (use previous or 0)
            if deviation is None:
                deviation = deviations[-1] if deviations else 0

            deviations.append(deviation)
            frame_count += 1

            if frame_count % 10 == 0:
                self.progress_signal.emit(int(frame_count / total_frames * 100))

        cap.release()
        self.analysis_complete_signal.emit(deviations)

# --- Video Thread for Playback ---
class VideoThread(QThread):
    change_pixmap_signal = Signal(np.ndarray, np.ndarray, np.ndarray) # Result, Edges, ROI
    progress_signal = Signal(int)
    duration_signal = Signal(int)

    def __init__(self, video_path, params):
        super().__init__()
        self.video_path = video_path
        self.params = params
        self._run_flag = True
        self._play_flag = True # Start playing automatically
        self.detector = HoughLaneDetector()
        self.cap = None
        self.seek_req = -1
        self.mutex = QMutex()

    def run(self):
        self.cap = cv2.VideoCapture(self.video_path)
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration_signal.emit(total_frames)

        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        while self._run_flag:
            frame_to_read = -1

            # Handle Seek
            if self.seek_req >= 0:
                self.mutex.lock()
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.seek_req)
                frame_to_read = self.seek_req
                self.seek_req = -1
                self.mutex.unlock()

            # If paused and no seek, sleep
            if not self._play_flag and frame_to_read == -1:
                self.msleep(50)
                continue

            ret, frame = self.cap.read()
            if not ret:
                self._play_flag = False
                continue

            current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            self.progress_signal.emit(current_frame)

            # Detect (Real-time, allows tuning)
            left_line, right_line, intermediates = self.detector.detect(frame, self.params)

            # Analyze
            lane_center = calculate_lane_center(left_line, right_line, height)
            deviation = calculate_deviation(lane_center, width)

            # Visualize
            processed_frame = draw_overlay(frame, left_line, right_line, lane_center, deviation)

            # Prepare intermediates
            edges_frame = cv2.cvtColor(intermediates['edges'], cv2.COLOR_GRAY2BGR)
            roi_frame = cv2.cvtColor(intermediates['masked_edges'], cv2.COLOR_GRAY2BGR)

            self.change_pixmap_signal.emit(processed_frame, edges_frame, roi_frame)

            # Only sleep if playing (to maintain FPS), if seeking we want instant update
            if self._play_flag:
                self.msleep(30)

        self.cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()

    def play_pause(self):
        self._play_flag = not self._play_flag

    def seek(self, frame_idx):
        self.mutex.lock()
        self.seek_req = frame_idx
        self.mutex.unlock()

    def update_params(self, params):
        self.params = params

class ConfigParams:
    def __init__(self):
        self.RESIZE_WIDTH = config.RESIZE_WIDTH
        self.RESIZE_HEIGHT = config.RESIZE_HEIGHT
        self.CANNY_LOW_THRESHOLD = config.CANNY_LOW_THRESHOLD
        self.CANNY_HIGH_THRESHOLD = config.CANNY_HIGH_THRESHOLD
        self.BLUR_KERNEL_SIZE = config.BLUR_KERNEL_SIZE
        self.ROI_TOP_WIDTH_PCT = config.ROI_TOP_WIDTH_PCT
        self.ROI_BOTTOM_WIDTH_PCT = config.ROI_BOTTOM_WIDTH_PCT
        self.ROI_HEIGHT_PCT = config.ROI_HEIGHT_PCT
        self.ROI_VERTICAL_SHIFT_PCT = config.ROI_VERTICAL_SHIFT_PCT
        self.HOUGH_RHO = config.HOUGH_RHO
        self.HOUGH_THETA = config.HOUGH_THETA
        self.HOUGH_THRESHOLD = config.HOUGH_THRESHOLD
        self.HOUGH_MIN_LINE_LENGTH = config.HOUGH_MIN_LINE_LENGTH
        self.HOUGH_MAX_LINE_GAP = config.HOUGH_MAX_LINE_GAP
        self.SLOPE_THRESHOLD_MIN = config.SLOPE_THRESHOLD_MIN
        self.SLOPE_THRESHOLD_MAX = config.SLOPE_THRESHOLD_MAX

class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=3, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super(MplCanvas, self).__init__(self.fig)

        self.axes.set_title("Lateral Deviation (Full Video)")
        self.axes.set_xlabel("Frame")
        self.axes.set_ylabel("Deviation (px)")
        self.axes.grid(True)

        self.line_ref = None
        self.cursor_line = None

    def plot_data(self, data):
        self.axes.clear()
        self.axes.set_title("Lateral Deviation (Full Video)")
        self.axes.set_xlabel("Frame")
        self.axes.set_ylabel("Deviation (px)")
        self.axes.grid(True)

        x = np.arange(len(data))
        self.axes.plot(x, data, 'b-', alpha=0.6, label='Deviation')

        # Fixed Y-axis based on data
        max_val = np.max(np.abs(data)) if len(data) > 0 else 50
        limit = max_val * 1.5
        self.axes.set_ylim(-limit, limit)
        self.axes.set_xlim(0, len(data))

        # Init cursor
        self.cursor_line = self.axes.axvline(x=0, color='r', linestyle='-', linewidth=2)

        self.draw()

    def set_cursor(self, frame_idx):
        if self.cursor_line:
            self.cursor_line.set_xdata([frame_idx])
            self.draw()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lane Detection System - Demo Mode")
        self.resize(1200, 900)

        self.params = ConfigParams()
        self.video_thread = None
        self.analysis_thread = None
        self.is_slider_pressed = False

        self.init_ui()

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)

        layout = QGridLayout()
        main_widget.setLayout(layout)

        # --- Top Control Bar (Row 0) ---
        top_controls = QWidget()
        top_layout = QHBoxLayout()
        top_controls.setLayout(top_layout)

        self.btn_load = QPushButton("Load Video")
        self.btn_load.clicked.connect(self.load_video)
        top_layout.addWidget(self.btn_load)

        self.btn_recalc = QPushButton("Re-calculate")
        self.btn_recalc.clicked.connect(self.recalculate)
        self.btn_recalc.setEnabled(False)
        top_layout.addWidget(self.btn_recalc)

        self.btn_play = QPushButton("Play")
        self.btn_play.clicked.connect(self.play_pause_video)
        self.btn_play.setEnabled(False)
        top_layout.addWidget(self.btn_play)

        self.slider_progress = QSlider(Qt.Horizontal)
        self.slider_progress.setRange(0, 100)
        self.slider_progress.sliderPressed.connect(self.on_slider_pressed)
        self.slider_progress.sliderReleased.connect(self.on_slider_released)
        self.slider_progress.valueChanged.connect(self.on_slider_moved)
        top_layout.addWidget(self.slider_progress)

        layout.addWidget(top_controls, 0, 0, 1, 2)

        # --- Row 1: Result Video | Canny Sliders ---
        self.lbl_result = self.create_video_label("Final Result")
        layout.addWidget(self.lbl_result, 1, 0)

        canny_group = QGroupBox("Canny Parameters")
        canny_layout = QVBoxLayout()
        self.slider_canny_low = self.create_slider("Low Threshold", 0, 255, self.params.CANNY_LOW_THRESHOLD, canny_layout)
        self.slider_canny_high = self.create_slider("High Threshold", 0, 255, self.params.CANNY_HIGH_THRESHOLD, canny_layout)
        canny_layout.addStretch()
        canny_group.setLayout(canny_layout)
        layout.addWidget(canny_group, 1, 1)

        # --- Row 2: Canny Video | Hough Sliders ---
        self.lbl_canny = self.create_video_label("Canny Edges")
        layout.addWidget(self.lbl_canny, 2, 0)

        hough_group = QGroupBox("Hough Parameters")
        hough_layout = QVBoxLayout()
        self.slider_hough_threshold = self.create_slider("Threshold", 10, 200, self.params.HOUGH_THRESHOLD, hough_layout)
        self.slider_hough_min_len = self.create_slider("Min Line Length", 10, 200, self.params.HOUGH_MIN_LINE_LENGTH, hough_layout)
        self.slider_hough_max_gap = self.create_slider("Max Line Gap", 10, 200, self.params.HOUGH_MAX_LINE_GAP, hough_layout)
        hough_layout.addStretch()
        hough_group.setLayout(hough_layout)
        layout.addWidget(hough_group, 2, 1)

        # --- Row 3: ROI Video | Plot ---
        self.lbl_roi = self.create_video_label("ROI Mask")
        layout.addWidget(self.lbl_roi, 3, 0)

        self.canvas = MplCanvas(self, width=5, height=3, dpi=100)
        layout.addWidget(self.canvas, 3, 1)

        # Layout Stretches
        layout.setRowStretch(0, 0)
        layout.setRowStretch(1, 1)
        layout.setRowStretch(2, 1)
        layout.setRowStretch(3, 1)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 1)

        # Loading Overlay (Simple Label for now)
        self.lbl_loading = QLabel("Analyzing...", self)
        self.lbl_loading.setAlignment(Qt.AlignCenter)
        self.lbl_loading.setStyleSheet("background-color: rgba(0,0,0,150); color: white; font-size: 24px;")
        self.lbl_loading.hide()

        self.current_video_path = None

    def resizeEvent(self, event):
        self.lbl_loading.resize(self.size())
        super().resizeEvent(event)

    def create_video_label(self, title):
        container = QWidget()
        layout = QVBoxLayout()
        container.setLayout(layout)
        layout.setContentsMargins(0,0,0,0)

        title_lbl = QLabel(title)
        title_lbl.setAlignment(Qt.AlignCenter)
        title_lbl.setStyleSheet("font-weight: bold; color: white;")

        img_lbl = QLabel()
        img_lbl.setAlignment(Qt.AlignCenter)
        img_lbl.setStyleSheet("background-color: black;")
        img_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        layout.addWidget(title_lbl)
        layout.addWidget(img_lbl)

        container.img_lbl = img_lbl
        return container

    def create_slider(self, label_text, min_val, max_val, init_val, parent_layout):
        container = QWidget()
        layout = QVBoxLayout()
        container.setLayout(layout)

        label = QLabel(f"{label_text}: {init_val}")
        slider = QSlider(Qt.Horizontal)
        slider.setRange(min_val, max_val)
        slider.setValue(init_val)
        slider.valueChanged.connect(lambda v: self.update_param(label, label_text, v))

        layout.addWidget(label)
        layout.addWidget(slider)
        parent_layout.addWidget(container)
        return slider

    def update_param(self, label_widget, name, value):
        label_widget.setText(f"{name}: {value}")
        if name == "Low Threshold": self.params.CANNY_LOW_THRESHOLD = value
        elif name == "High Threshold": self.params.CANNY_HIGH_THRESHOLD = value
        elif name == "Threshold": self.params.HOUGH_THRESHOLD = value
        elif name == "Min Line Length": self.params.HOUGH_MIN_LINE_LENGTH = value
        elif name == "Max Line Gap": self.params.HOUGH_MAX_LINE_GAP = value

        if self.video_thread:
            self.video_thread.update_params(self.params)

    def load_video(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Open Video", "", "Video Files (*.mp4 *.avi *.mov)")
        if file_name:
            self.current_video_path = file_name
            self.start_analysis(file_name)

    def recalculate(self):
        if self.current_video_path:
            # Stop video if playing
            if self.video_thread:
                self.video_thread.stop()
            self.start_analysis(self.current_video_path)

    def start_analysis(self, path):
        self.lbl_loading.show()
        self.lbl_loading.raise_()
        self.btn_load.setEnabled(False)
        self.btn_recalc.setEnabled(False)
        self.btn_play.setEnabled(False)

        self.analysis_thread = AnalysisThread(path, self.params)
        self.analysis_thread.analysis_complete_signal.connect(lambda data: self.on_analysis_complete(path, data))
        self.analysis_thread.start()

    def on_analysis_complete(self, path, data):
        self.lbl_loading.hide()
        self.btn_load.setEnabled(True)
        self.btn_recalc.setEnabled(True)
        self.canvas.plot_data(data)
        self.start_video(path)

    def start_video(self, path):
        if self.video_thread:
            self.video_thread.stop()

        self.video_thread = VideoThread(path, self.params)
        self.video_thread.change_pixmap_signal.connect(self.update_images)
        self.video_thread.duration_signal.connect(self.set_duration)
        self.video_thread.progress_signal.connect(self.update_progress)
        self.video_thread.start()

        self.btn_play.setEnabled(True)
        self.btn_play.setText("Pause")

    def play_pause_video(self):
        if self.video_thread:
            self.video_thread.play_pause()
            self.btn_play.setText("Pause" if self.btn_play.text() == "Play" else "Play")

    def set_duration(self, duration):
        self.slider_progress.setRange(0, duration)

    def update_progress(self, frame):
        if not self.is_slider_pressed:
            self.slider_progress.setValue(frame)
        self.canvas.set_cursor(frame)

    def on_slider_pressed(self):
        self.is_slider_pressed = True
        if self.video_thread and self.btn_play.text() == "Pause":
            self.play_pause_video()

    def on_slider_released(self):
        self.is_slider_pressed = False
        if self.video_thread:
            self.video_thread.seek(self.slider_progress.value())
            self.canvas.set_cursor(self.slider_progress.value())

    def on_slider_moved(self, value):
        if self.is_slider_pressed:
            self.canvas.set_cursor(value)
            if self.video_thread:
                self.video_thread.seek(value)

    def update_images(self, result, edges, roi):
        self.set_image(self.lbl_result.img_lbl, result)
        self.set_image(self.lbl_canny.img_lbl, edges)
        self.set_image(self.lbl_roi.img_lbl, roi)

    def set_image(self, label, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        p = convert_to_Qt_format.scaled(label.width(), label.height(), Qt.KeepAspectRatio)
        label.setPixmap(QPixmap.fromImage(p))

    def closeEvent(self, event):
        if self.video_thread:
            self.video_thread.stop()
        if self.analysis_thread:
            self.analysis_thread.wait()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
