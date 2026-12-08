"""Swim Review desktop window."""
import argparse
import json
import asyncio
import re
from collections import deque
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic

import numpy as np
from PySide6 import QtCore as QtC, QtGui as QtG, QtWidgets as QtW
import pyqtgraph as pg
from serial.tools.list_ports import comports

from demo.telemetry import DeviceError, Metadata, Sample, serial_events
from swim_review.recording import (
    Motion, Segment, example_recording, export_segments, load_recording, read_review, save_review,
)
from swim_review import coach, strokes
from swim_review.scene import AXES, ICE, PoolView, WatchView
from tools.session_io import LABELS, new_output
from tools.swim_ble import preview_events

STYLE = """
QWidget { background: #0b1320; color: #e9f3fb; font-family: "Helvetica Neue"; font-size: 13px; }
QWidget#card { background: #111e2d; border: 1px solid #24394e; border-radius: 12px; }
QWidget#card QLabel, QLabel#muted, QLabel#heading, QLabel#kicker, QLabel#metric { background: transparent; }
QLabel#title { font-size: 30px; font-weight: 650; color: #f3faff; }
QLabel#heading { font-size: 16px; font-weight: 650; }
QLabel#kicker { font-family: Menlo; font-size: 11px; font-weight: 650; color: #65e5e9; }
QLabel#muted { color: #9cb5ca; }
QLabel#metric { font-family: Menlo; font-size: 13px; color: #aeeef1; }
QPushButton, QToolButton, QComboBox, QDoubleSpinBox, QLineEdit {
    background: #17293b; color: #ecf7fd; border: 1px solid #28475e; border-radius: 6px;
    padding: 5px 9px; min-height: 18px; }
QComboBox { padding-right: 22px; }
QComboBox::drop-down { subcontrol-origin: padding; width: 18px; }
QComboBox QAbstractItemView { background: #142638; selection-background-color: #27667a; }
QPushButton:hover, QToolButton:hover { background: #203e53; border-color: #4b8191; }
QPushButton:checked, QToolButton:checked { color: #c8fffc; background: #214e5b; border-color: #3b8994; }
QPushButton#primary { background: #60e2e6; color: #062130; font-weight: 700; border-color: #63e4e8; }
QPushButton#primary:hover { background: #9cf4f3; }
QPushButton:disabled, QToolButton:disabled { color: #8199b0; background: #142234; border-color: #1b3040; }
QPushButton#primary:disabled { color: #8199b0; background: #142234; border-color: #1b3040; }
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus, QPushButton:focus { border-color: #67e4e8; }
QSlider::groove:horizontal { height: 4px; background: #2c4960; border-radius: 2px; }
QSlider::handle:horizontal { width: 12px; margin: -5px 0; background: #66e7ee; border-radius: 6px; }
QTableWidget { background: #0e1a28; alternate-background-color: #122236; gridline-color: #253a4e;
    border: 1px solid #263d53; border-radius: 5px; selection-background-color: #264f64; }
QHeaderView::section { background: #16283b; color: #b4ccde; padding: 5px; border: 0; }
QScrollArea { background: transparent; border: 0; }
QToolTip { background: #182d41; color: #f5fbff; border: 1px solid #43748b; padding: 4px; }
"""

PROVENANCE = {
    "signal_inferred": "Manual review of IMU signal",
    "planned_timing": "Planned timing",
    "swimmer_report": "Swimmer report",
    "mentor_approved_observation": "Mentor-approved observation",
    "uncertain": "Uncertain",
}


def label(value, role="", wrap=False):
    item = QtW.QLabel(value)
    item.setObjectName(role)
    item.setWordWrap(wrap)
    return item


def button(value, callback, primary=False, checked=None, tip=""):
    item = QtW.QPushButton(value)
    if primary:
        item.setObjectName("primary")
    if checked is None:
        item.clicked.connect(callback)
    else:
        item.setCheckable(True)
        item.setChecked(checked)
        item.toggled.connect(callback)
    if tip:
        item.setToolTip(tip)
    return item


def combo(values):
    item = QtW.QComboBox()
    for text, value in values:
        item.addItem(text, value)
    return item


def row(*items, gap=7):
    layout = QtW.QHBoxLayout()
    layout.setSpacing(gap)
    for item in items:
        if item is None:
            layout.addStretch(1)
        else:
            layout.addWidget(item)
    return layout


def card():
    shell = QtW.QWidget()
    shell.setObjectName("card")
    layout = QtW.QVBoxLayout(shell)
    layout.setContentsMargins(13, 11, 13, 11)
    layout.setSpacing(8)
    return shell, layout


def clock_text(seconds):
    minutes, secs = divmod(max(0.0, seconds), 60)
    return f"{int(minutes):02d}:{secs:05.2f}"


class SignalPlots:
    POSE = (("FUSED XYZ DISPLACEMENT", "m"), ("FUSED ROLL / PITCH / YAW", "°"))
    RAW = (("RAW ACCELERATION", "g"), ("RAW ANGULAR RATE", "°/s"))

    def __init__(self, seek):
        self.seek = seek
        self.plots = []
        self.lines = []
        self.cursors = []
        self.saved = []
        self.raw = False
        for title, units in self.POSE:
            plot = pg.PlotWidget(background="#0c1928")
            plot.setTitle(title, color="#a8c6da", size="8pt")
            plot.setLabel("left", units, color="#a8c6da")
            plot.showGrid(x=True, y=True, alpha=.18)
            plot.setMenuEnabled(False)
            plot.hideButtons()
            plot.setMouseEnabled(x=True, y=False)
            plot.getAxis("left").setWidth(52)
            for axis in ("left", "bottom"):
                plot.getAxis(axis).setTextPen("#9fbad0")
                plot.getAxis(axis).setPen("#3a546a")
            plot.setMinimumHeight(104)
            if self.plots:
                plot.setXLink(self.plots[0])
                plot.setLabel("bottom", "Elapsed time (s)", color="#a8c6da")
            else:
                plot.getAxis("bottom").setStyle(showValues=False)
            self.lines.append([plot.plot(pen=pg.mkPen(color, width=1.25)) for color in AXES])
            cursor = pg.InfiniteLine(pen=pg.mkPen(ICE, width=1.25))
            cursor.setZValue(18)
            plot.addItem(cursor, ignoreBounds=True)
            plot.scene().sigMouseClicked.connect(lambda event, view=plot: self.click(event, view))
            self.cursors.append(cursor)
            self.plots.append(plot)
            self.saved.append([])
        self.region = pg.LinearRegionItem((0, 1), brush=(85, 231, 239, 23), pen=(97, 211, 233, 200))
        self.region.setZValue(12)
        self.plots[0].addItem(self.region, ignoreBounds=True)
        self.region.hide()

    def click(self, event, plot):
        box = plot.getViewBox()
        if not event.isAccepted() and event.button() == QtC.Qt.MouseButton.LeftButton:
            if box.sceneBoundingRect().contains(event.scenePos()):
                self.seek(box.mapSceneToView(event.scenePos()).x())

    def set_raw(self, enabled):
        self.raw = enabled
        for plot, (title, units) in zip(self.plots, self.RAW if enabled else self.POSE):
            plot.setTitle(title, color="#a8c6da", size="8pt")
            plot.setLabel("left", units, color="#a8c6da")

    def set_data(self, times, first, second, connected="finite"):
        # Pair each discontinuity with a NaN at the gap's left edge. Finite-connected curves
        # can then use pyqtgraph's peak downsampling without ever joining across that gap.
        if isinstance(connected, np.ndarray):
            gaps = np.flatnonzero(~connected)
            times = np.insert(times, gaps + 1, times[gaps])
            first = np.insert(first, gaps + 1, np.nan, axis=0)
            second = np.insert(second, gaps + 1, np.nan, axis=0)
        for curves, signals in zip(self.lines, (first, second)):
            for curve, values in zip(curves, signals.T):
                curve.setData(times, values, connect="finite", autoDownsample=True)

    def set_replay_data(self, recording, offset=0):
        connected = recording.connected.copy()
        if self.raw:
            first, second = recording.accel, recording.gyro
        else:
            first, second = recording.positions - offset, recording.angles
            connected[:-1] &= recording.runs[:-1] == recording.runs[1:]
        self.set_data(recording.elapsed, first, second, connected)

    def set_mode(self, recording):
        for plot in self.plots:
            plot.setMouseEnabled(x=recording is not None, y=False)
        if recording:
            self.region.setBounds((0, recording.duration))
            self.region.setRegion((0, min(5, recording.duration)))
            self.region.show()
            self.set_replay_data(recording)
            self.plots[0].setXRange(0, recording.duration, padding=0)
        else:
            self.region.hide()
            self.set_data(np.empty(0), np.empty((0, 3)), np.empty((0, 3)))

    def set_cursor(self, elapsed):
        for cursor in self.cursors:
            cursor.setValue(elapsed)

    def set_segments(self, recording, segments):
        for plot, items in zip(self.plots, self.saved):
            for item in items:
                plot.removeItem(item)
            items.clear()
            if recording:
                for segment in segments:
                    shade = (41, 157, 160, 36) if segment.kind == "length" else (162, 138, 230, 32)
                    band = pg.LinearRegionItem((recording.to_elapsed(segment.start_us),
                                                recording.to_elapsed(segment.end_us)),
                                               movable=False, brush=shade, pen=shade)
                    band.setAcceptedMouseButtons(QtC.Qt.MouseButton.NoButton)
                    band.setZValue(-5)
                    plot.addItem(band, ignoreBounds=True)
                    items.append(band)


class ReviewWindow(QtW.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Swim Review")
        self.resize(1390, 880)
        self.setMinimumSize(970, 730)
        self.setAcceptDrops(True)

        self.generation = 0
        self.messages = SimpleQueue()
        self.cancel = Event()
        self.reset_motion = Event()
        self.recording = None
        self.stroke_model = None
        self.segments = []
        self.editing = None
        self.dirty = False
        self.play_origin = None
        self.elapsed = 0.
        self.clear_index = 0
        self.view_offset = np.zeros(3)
        self.source = "idle"
        self.live_history = deque(maxlen=3500)
        self.live_points = []
        self.live_pose = None
        self.live_epoch = None
        self.live_seen = None
        self.live_wait = None
        self.live_transport = "USB"
        self.build_ui()

        self.timer = QtC.QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    def build_ui(self):
        central = QtW.QWidget()
        self.setCentralWidget(central)
        layout = QtW.QVBoxLayout(central)
        layout.setContentsMargins(20, 14, 20, 13)
        layout.setSpacing(10)
        title = label("Swim Review", "title")
        self.subtitle = label("Connect the watch or open a logger recording.", "muted")
        title_box = QtW.QWidget()
        title_block = QtW.QVBoxLayout(title_box)
        title_block.setContentsMargins(0, 0, 0, 0)
        title_block.setSpacing(2)
        title_block.addWidget(title)
        title_block.addWidget(self.subtitle)
        self.coach_button = button("Coach feedback", lambda: coach.show(self), primary=True)
        header = row(title_box, None, self.coach_button,
                     button("Open example", lambda: self.load(None)),
                     button("Live watch", self.show_live_controls),
                     button("Open SD recording…", self.pick_recording, primary=True), gap=9)
        layout.addLayout(header)

        main = QtW.QHBoxLayout()
        main.setSpacing(12)
        layout.addLayout(main, 1)
        left, content = card()
        right, right_box = card()
        right.setFixedWidth(318)
        main.addWidget(left, 1)
        main.addWidget(right)

        self.watch = WatchView()
        self.pool = PoolView()
        self.scene = QtW.QStackedWidget()
        self.scene.addWidget(self.watch)
        self.scene.addWidget(self.pool)
        self.scene.setSizePolicy(QtW.QSizePolicy.Policy.Expanding, QtW.QSizePolicy.Policy.Expanding)
        self.watch_tab = button("3D watch", lambda: self.scene.setCurrentWidget(self.watch))
        self.pool_tab = button("Pool lane", lambda: self.scene.setCurrentWidget(self.pool))
        tab_group = QtW.QButtonGroup(self)
        for tab in (self.watch_tab, self.pool_tab):
            tab.setCheckable(True)
            tab_group.addButton(tab)
        self.watch_tab.setChecked(True)
        self.scene.currentChanged.connect(self.update_scene_title)
        self.frame_title = label("RELATIVE MOTION", "kicker")
        self.extent = label("0.25 m cube", "metric")
        self.extent.setToolTip("The watch model enlarges at wide zoom. Its centre and the trail use the displayed metre scale.")
        content.addLayout(row(self.frame_title, self.extent, None, self.watch_tab, self.pool_tab))
        content.addWidget(self.scene, 3)
        self.axes_toggle = button("XYZ", self.watch.show_axes, checked=True, tip="Show the red X, blue Y and green Z axes.")
        self.cube_toggle = button("Cube", self.watch.show_cube, checked=True)
        self.trail_toggle = button("Trail", self.watch.trail.setVisible, checked=True)
        self.auto_toggle = button("Auto fit", self.auto_fit, checked=True)
        self.anchor = button("Re-zero", self.anchor_here, tip="Live: hold the device still for two seconds after re-zeroing.")
        self.scene_tools = QtW.QWidget()
        self.scene_tools.setLayout(row(self.axes_toggle, self.cube_toggle, self.trail_toggle, self.auto_toggle,
                                       button("Clear trail", self.clear_trail), None,
                                       button("Fit view", self.fit_view), self.anchor))
        self.scene_tools.layout().setContentsMargins(0, 0, 0, 0)
        content.addWidget(self.scene_tools)

        self.plots = SignalPlots(self.seek_from_chart)
        raw_plots = button("Raw sensors", self.toggle_raw_plots, checked=False,
                           tip="Switch between fused pose and raw accelerometer/gyro readings.")
        content.addLayout(row(label("MOTION TIMELINE", "kicker"), raw_plots, None, *[
            label(f'<span style="color:{color}">●</span> {axis}', "muted") for color, axis in zip(AXES, "XYZ")
        ]))
        for plot in self.plots.plots:
            content.addWidget(plot, 1)

        self.play = button("Play", self.toggle_play, primary=True)
        self.slider = QtW.QSlider(QtC.Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self.slider_changed)
        self.rate = combo([("0.25×", .25), ("0.5×", .5), ("1×", 1.), ("2×", 2.), ("4×", 4.)])
        self.rate.setCurrentIndex(2)
        self.rate.currentIndexChanged.connect(self.change_rate)
        self.time_label = label("00:00.00 / 00:00.00", "metric")
        self.transport = QtW.QWidget()
        self.transport.setLayout(row(self.play, self.slider, self.time_label, self.rate))
        self.transport.layout().setContentsMargins(0, 0, 0, 0)
        content.addWidget(self.transport)

        self.mode_label = label("LIVE USB", "kicker")
        self.status_title = label("Connect the watch", "heading", wrap=True)
        self.readout = label("XYZ  +0.000  +0.000  +0.000 m", "metric", wrap=True)
        self.angle_readout = label("Roll / pitch / yaw   —", "metric", wrap=True)
        self.boot_clock = label("", "metric", wrap=True)
        self.hint = label("Drag to orbit · scroll to zoom. Relative displacement drifts over time.", "muted", wrap=True)
        right_box.addWidget(self.mode_label)
        right_box.addWidget(self.status_title)
        right_box.addWidget(self.readout)
        right_box.addWidget(self.angle_readout)
        right_box.addWidget(self.boot_clock)
        right_box.addWidget(self.hint)
        self.details = QtW.QStackedWidget()
        right_box.addWidget(self.details, 1)
        self.make_live_panel()
        self.make_review_panel()
        self.update_modes()

    def make_live_panel(self):
        page = QtW.QWidget()
        layout = QtW.QVBoxLayout(page)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.addWidget(label("SERIAL PORT", "kicker"))
        self.ports = QtW.QComboBox()
        self.ports.setEditable(True)
        self.ports.setInsertPolicy(QtW.QComboBox.InsertPolicy.NoInsert)
        self.ports.lineEdit().setPlaceholderText("/dev/cu.usbmodem…")
        layout.addLayout(row(self.ports, button("Scan", self.scan_ports)))
        self.connect = button("Connect", self.connect_clicked, primary=True)
        layout.addWidget(self.connect)
        self.connect_ble = button("Connect over Bluetooth", self.connect_bluetooth)
        layout.addWidget(self.connect_ble)
        layout.addWidget(label("Use the demo50 firmware for live USB. Hold the watch still for two seconds to set the origin.", "muted", wrap=True))
        self.live_stats = label("", "metric", wrap=True)
        layout.addWidget(self.live_stats)
        layout.addStretch()
        self.details.addWidget(page)
        self.scan_ports()

    def make_review_panel(self):
        page = QtW.QWidget()
        outer = QtW.QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QtW.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtC.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        controls = QtW.QWidget()
        layout = QtW.QVBoxLayout(controls)
        layout.setContentsMargins(0, 6, 0, 2)
        layout.setSpacing(7)
        outer.addWidget(scroll)
        scroll.setWidget(controls)

        self.pool_length = QtW.QDoubleSpinBox()
        self.pool_length.setRange(1, 200)
        self.pool_length.setDecimals(1)
        self.pool_length.setSuffix(" m")
        self.pool_length.setValue(25)
        self.pool_length.valueChanged.connect(self.pool_length_changed)
        layout.addLayout(row(label("Pool length", "muted"), None, self.pool_length))
        layout.addLayout(row(label("MARK INTERVALS", "kicker"), None,
                             button("New", self.new_segment, tip="Start a new interval at the playhead.")))
        self.range_label = label("", "metric")
        self.range_label.setSizePolicy(QtW.QSizePolicy.Policy.Preferred, QtW.QSizePolicy.Policy.Fixed)
        layout.addWidget(self.range_label)
        layout.addLayout(row(button("Set start", lambda: self.mark_boundary(True)),
                             button("Set end", lambda: self.mark_boundary(False))))
        self.plots.region.sigRegionChanged.connect(self.update_range_text)

        self.trial_id = QtW.QLineEdit()
        self.trial_id.setPlaceholderText("Segment ID")
        self.trial_id.setToolTip("A unique segment ID, such as length-01.")
        self.segment_type = combo([("Length", "length"), ("Stroke", "stroke"), ("Phase", "phase"), ("Other interval", "other")])
        self.segment_type.currentIndexChanged.connect(self.suggest_segment_id)
        self.segment_label = combo([(name.replace("_", " ").title(), name) for name in
                                    ("FREESTYLE", *sorted(LABELS - {"FREESTYLE"}))])
        self.provenance = combo([(text, key) for key, text in PROVENANCE.items()])
        self.provenance.setToolTip("Keep the source of the label and timing. Signal review is exploratory.")
        layout.addLayout(row(self.trial_id, self.segment_type))
        layout.addWidget(self.segment_label)
        layout.addWidget(self.provenance)
        self.save_segment = button("Add segment", self.store_segment, primary=True)
        self.remove_segment = button("Remove", self.delete_segment)
        layout.addLayout(row(self.save_segment, self.remove_segment))
        self.mark_message = label("", "muted", wrap=True)
        self.mark_message.hide()
        layout.addWidget(self.mark_message)

        self.table = QtW.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(("Segment", "Label", "Time"))
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QtW.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtW.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QtW.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(25)
        self.table.horizontalHeader().setSectionResizeMode(0, QtW.QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QtW.QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().resizeSection(2, 65)
        self.table.setMinimumHeight(109)
        self.table.setMaximumHeight(210)
        self.table.itemSelectionChanged.connect(self.select_segment)
        layout.addWidget(self.table, 1)
        self.stroke_feedback = label("", "metric", wrap=True)
        layout.addWidget(self.stroke_feedback)
        layout.addWidget(button("Export coach review…", self.export_coach_review))
        layout.addWidget(button("Export stroke feedback…", self.export_stroke_feedback))
        layout.addWidget(button("Export stroke features…", self.export_stroke_features))
        layout.addLayout(row(button("Train classifier…", self.train_classifier),
                             button("Load classifier…", self.pick_classifier)))
        layout.addLayout(row(button("Load marks…", self.load_marks), button("Save marks…", self.save_marks)))
        self.export_button = button("Export labeled CSV…", self.export)
        layout.addWidget(self.export_button)
        layout.addStretch()
        self.details.addWidget(page)

    def update_scene_title(self, _index=None):
        schematic = self.scene.currentWidget() is self.pool
        self.frame_title.setText("POOL SCHEMATIC" if schematic else "RELATIVE MOTION")
        self.scene_tools.setVisible(not schematic)
        self.extent.setVisible(not schematic)

    def update_modes(self):
        replay = self.recording is not None
        self.coach_button.setEnabled(replay)
        self.details.setCurrentIndex(int(replay))
        self.mode_label.setText("SD REPLAY" if replay else f"LIVE {self.live_transport.upper()}")
        self.boot_clock.setVisible(replay)
        self.transport.setVisible(replay)
        self.pool_tab.setEnabled(replay)
        if not replay:
            self.watch_tab.setChecked(True)
            self.scene.setCurrentWidget(self.watch)
        self.anchor.setText("Set view origin" if replay else "Re-zero")
        self.anchor.setToolTip("Center the current estimate in the cube." if replay else
                               "Hold the watch still for two seconds after re-zeroing.")

    def auto_fit(self, state):
        self.watch.auto_fit = state
        if state:
            self.fit_view()

    def fit_view(self):
        self.watch.reset_camera()
        self.extent.setText(f"{2 * self.watch.half:.2f} m cube")

    def scan_ports(self):
        previous = self.ports.currentText().strip()
        ports = sorted(comports(), key=lambda port: (port.vid != 0x303A, port.device))
        with QtC.QSignalBlocker(self.ports):
            self.ports.clear()
            self.ports.addItems([port.device for port in ports])
            if previous:
                self.ports.setCurrentText(previous)

    def confirm_unsaved(self):
        if not self.dirty:
            return True
        choice = QtW.QMessageBox.question(
            self, "Unsaved marks", "Discard changes to the current recording’s marks?",
            QtW.QMessageBox.StandardButton.Discard | QtW.QMessageBox.StandardButton.Cancel,
            QtW.QMessageBox.StandardButton.Cancel)
        return choice == QtW.QMessageBox.StandardButton.Discard

    def stop_worker(self):
        self.cancel.set()
        self.generation += 1
        self.cancel = Event()
        self.reset_motion = Event()
        self.live_wait = None

    def show_live_controls(self):
        if self.recording and not self.confirm_unsaved():
            return
        if self.source == "live":
            return
        self.stop_worker()
        self.source = "idle"
        self.recording = None
        self.segments.clear()
        self.plots.set_segments(None, ())
        self.dirty = False
        self.pause()
        self.plots.set_mode(None)
        self.subtitle.setText("Connect a XIAO over Bluetooth or USB to view its movement.")
        self.status_title.setText("Connect the watch")
        self.live_stats.clear()
        self.connect.setText("Connect")
        self.live_pose = None
        self.live_history.clear()
        self.live_points.clear()
        self.update_modes()
        self.draw_live()
        self.scan_ports()

    def connect_clicked(self):
        if self.source == "live":
            self.stop_worker()
            self.source = "idle"
            self.connect.setText("Connect")
            self.status_title.setText(f"{self.live_transport} disconnected")
            return
        port = self.ports.currentText().strip()
        if port:
            self.start_live(port)

    def start_live(self, port):
        self.start_live_source("USB", port)

    def connect_bluetooth(self):
        if self.source != "live":
            self.start_live_source("Bluetooth")

    def start_live_source(self, transport, device=None):
        self.stop_worker()
        self.source = "live"
        self.live_transport = transport
        self.live_pose = None
        self.live_history.clear()
        self.live_points.clear()
        self.live_epoch = None
        self.live_seen = None
        self.live_wait = monotonic()
        self.subtitle.setText(f"Live {transport}" + (f"  /  {device}" if device else ""))
        self.status_title.setText("Waiting for sensor telemetry")
        self.connect.setText("Disconnect")
        self.draw_live()
        self.watch.reset_camera()
        self.update_modes()
        cancel, reset, generation = self.cancel, self.reset_motion, self.generation

        def worker():
            motion = None

            def receive(item):
                nonlocal motion
                if isinstance(item, Metadata) and (motion is None or motion.meta != item):
                    motion = Motion(item)
                    self.messages.put((generation, "meta", item))
                elif isinstance(item, DeviceError):
                    self.messages.put((generation, "live_error", item.message))
                elif isinstance(item, Sample) and motion is not None:
                    if reset.is_set():
                        motion.reset()
                        reset.clear()
                    self.messages.put((generation, "sample", (item, motion.push(item))))

            async def receive_bluetooth():
                async for item in preview_events(cancel, device):
                    receive(item)

            try:
                if transport == "Bluetooth":
                    asyncio.run(receive_bluetooth())
                else:
                    for item, _, _ in serial_events(device, cancel):
                        receive(item)
            except (OSError, ValueError, RuntimeError, ImportError) as error:
                self.messages.put((generation, "live_error", str(error)))
        Thread(target=worker, name="swim-live", daemon=True).start()

    def pick_recording(self):
        path, _ = QtW.QFileDialog.getOpenFileName(self, "Open SD recording", "/Volumes",
                                                  "Logger recording (*.BIN *.bin)")
        if path:
            self.load(path)

    def load(self, path, marks_path=None):
        if not self.confirm_unsaved():
            return
        self.stop_worker()
        self.source = "loading"
        self.pause()
        self.status_title.setText("Reading recording…")
        self.subtitle.setText(Path(path).name if path else "Loading the synthetic bench example")
        cancel, generation = self.cancel, self.generation

        def worker():
            try:
                result = (load_recording(path, cancel.is_set) if path else example_recording(cancel.is_set))
                if result is not None:
                    marks, length = read_review(marks_path, result) if marks_path else ([], 25)
                    self.messages.put((generation, "recording", (result, marks, length)))
            except (OSError, ValueError) as error:
                self.messages.put((generation, "load_error", str(error)))
        Thread(target=worker, name="swim-replay", daemon=True).start()

    def use_recording(self, recording, marks=None, pool_length=25):
        self.recording = recording
        self.source = "replay"
        self.segments = list(marks or [])
        self.dirty = False
        self.editing = None
        self.clear_index = 0
        self.view_offset[:] = 0
        with QtC.QSignalBlocker(self.pool_length):
            self.pool_length.setValue(pool_length)
        self.plots.set_mode(recording)
        with QtC.QSignalBlocker(self.slider):
            self.slider.setRange(0, max(1, int(np.ceil(recording.duration * 1000))))
        info = recording.report
        source_note = "synthetic practice" if strokes.provenance(recording) == "synthetic" else info["status"]
        self.subtitle.setText(f'{recording.name}  /  {source_note}  /  {info["target_hz"]} Hz nominal  /  {len(recording.raw):,} samples')
        self.update_modes()
        self.refresh_table()
        self.new_segment()
        self.seek(0)
        self.watch.reset_camera()

    def poll_messages(self):
        fresh = False
        while True:
            try:
                generation, kind, value = self.messages.get_nowait()
            except Empty:
                return fresh
            if generation != self.generation:
                continue
            if kind == "recording":
                self.use_recording(*value)
            elif kind == "load_error":
                self.source = "replay" if self.recording else "idle"
                self.status_title.setText("Could not open recording")
                self.subtitle.setText(self.recording.name if self.recording else "Open a logger recording or connect over USB.")
                QtW.QMessageBox.warning(self, "Open recording", value)
            elif kind == "meta":
                self.live_meta = value
            elif kind == "sample":
                self.receive_sample(*value)
                fresh = True
            elif kind == "live_error":
                self.stop_worker()
                self.source = "idle"
                self.connect.setText("Connect")
                self.status_title.setText(f"{self.live_transport} error")
                self.live_stats.setText(value)

    def tick(self):
        fresh = self.poll_messages()
        now = monotonic()
        if self.source == "replay" and self.play_origin is not None:
            base, started, speed = self.play_origin
            position = base + (now - started) * speed
            if position >= self.recording.duration:
                self.pause()
            self.seek(position)
        elif self.source == "live":
            if fresh:
                self.draw_live()
            elif self.live_seen is not None and now - self.live_seen > .8:
                self.status_title.setText(f"{self.live_transport} stream paused")
            elif (self.live_transport == "USB" and self.live_wait is not None
                  and self.live_seen is None and now - self.live_wait > 4):
                self.status_title.setText("No motion stream")
                self.live_stats.setText("Check the port and flash demo50 for live viewing.")

    def receive_sample(self, sample, pose):
        meta = self.live_meta
        previous = self.live_history[-1] if self.live_history else None
        if self.live_epoch is None or (previous and sample.t_us <= previous[0]):
            self.live_epoch = sample.t_us
            self.live_history.clear()
        position = pose.position if pose.position is not None else (np.nan,) * 3
        angles = pose.angles if pose.angles is not None else (np.nan,) * 3
        self.live_history.append((sample.t_us, sample.index, *[v / meta.accel_lsb_per_g for v in sample.accel],
                                  *[10 * v / meta.gyro_lsb_per_dps_x10 for v in sample.gyro],
                                  *position, *angles, pose.segment))
        self.live_seen = monotonic()
        self.live_pose = pose
        if pose.position is not None:
            self.live_points.append((*pose.position, pose.segment))
            if len(self.live_points) > 12000:
                points = self.live_points
                self.live_points = [item for i, item in enumerate(points[:-1])
                                    if not i % 2 or item[3] != points[i + 1][3] or
                                    (i and item[3] != points[i - 1][3])] + [points[-1]]

    def draw_live(self):
        points = np.asarray(self.live_points, dtype=float).reshape(-1, 4)
        pose = self.live_pose
        position = pose.position if pose else None
        self.watch.set_frame(pose.quaternion if pose else None, position, points[:, :3], points[:, 3])
        self.update_pose_readout(position, pose.angles if pose else None)
        if not self.live_history:
            return
        history = np.asarray(self.live_history)
        if len(history) >= 2:
            edge = np.searchsorted(history[:, 0], history[-1, 0] - 15e6)
            history = history[edge:]
        elapsed = (history[:, 0] - self.live_epoch) / 1e6
        connected = np.ones(len(history), dtype=bool)
        connected[:-1] = ((np.diff(history[:, 1]) == 1) &
                          (np.diff(history[:, 0]) <= 1_500_000 / self.live_meta.hz))
        if self.plots.raw:
            first, second = history[:, 2:5], history[:, 5:8]
        else:
            first, second = history[:, 8:11], history[:, 11:14]
            connected[:-1] &= np.diff(history[:, 14]) == 0
        self.plots.set_data(elapsed, first, second, connected)
        self.plots.plots[0].setXRange(max(0, elapsed[-1] - 15), max(15., elapsed[-1]), padding=0)
        self.plots.set_cursor(elapsed[-1])
        self.status_title.setText(pose.status if pose else "Hold the watch still for 2 seconds")
        self.live_stats.setText(f"{self.live_meta.hz} Hz nominal")

    def toggle_raw_plots(self, enabled):
        self.plots.set_raw(enabled)
        if self.recording is not None:
            self.plots.set_replay_data(self.recording, self.view_offset)
        elif self.source == "live":
            self.draw_live()

    def update_pose_readout(self, position, angles):
        self.extent.setText(f"{2 * self.watch.half:.2f} m cube")
        self.readout.setText("XYZ   —" if position is None else
                             "  ".join(f"{axis} {value:+.3f}" for axis, value in zip("XYZ", position)) + " m")
        self.angle_readout.setText("Roll / pitch / yaw   —" if angles is None else
                                   "  ".join(f"{axis} {value:+.1f}°" for axis, value in zip("RPY", angles)))

    def seek_from_chart(self, value):
        if self.recording and self.source == "replay":
            self.pause()
            self.seek(value)

    def slider_changed(self, milliseconds):
        self.pause()
        self.seek(milliseconds / 1000)

    def seek(self, elapsed):
        recording = self.recording
        if not recording:
            return
        self.elapsed = min(recording.duration, max(0., elapsed))
        with QtC.QSignalBlocker(self.slider):
            self.slider.setValue(round(self.elapsed * 1000))
        self.time_label.setText(f"{clock_text(self.elapsed)} / {clock_text(recording.duration)}")
        self.plots.set_cursor(self.elapsed)
        self.draw_replay()

    def draw_replay(self):
        recording = self.recording
        i = recording.cursor(self.elapsed)
        clock = f"Device time  {int(recording.t_us[i]):,} µs"
        events = recording.report.get("wireless_events")
        if events:
            clock += f'\nRecording {events["start_us"]:,}–{events["capture_end_us"]:,} µs'
        self.boot_clock.setText(clock)
        quat = recording.quaternions[i]
        position = recording.positions[i] - self.view_offset
        valid = np.isfinite(quat).all()
        points = (recording.positions[self.clear_index:i + 1] - self.view_offset
                  if i >= self.clear_index else np.empty((0, 3)))
        runs = recording.runs[self.clear_index:i + 1] if i >= self.clear_index else np.empty(0)
        self.watch.set_frame(quat if valid else None, position if valid else None, points, runs)
        self.update_pose_readout(position if valid else None, recording.angles[i] if valid else None)
        status = recording.report["status"].title()
        self.status_title.setText(f"{status} · {'fused pose' if valid else 'no pose at playhead'}")
        self.pool.set_frame(self.segments, int(recording.t_us[0]) + round(self.elapsed * 1e6),
                            self.pool_length.value())

    def pause(self):
        self.play_origin = None
        self.play.setText("Play")

    def toggle_play(self):
        if not self.recording or self.source != "replay":
            return
        if self.play_origin is not None:
            self.pause()
        else:
            if self.elapsed >= self.recording.duration:
                self.seek(0)
            self.play_origin = (self.elapsed, monotonic(), self.rate.currentData())
            self.play.setText("Pause")

    def change_rate(self, _index):
        if self.play_origin is not None:
            self.play_origin = (self.elapsed, monotonic(), self.rate.currentData())

    def clear_trail(self):
        if self.recording:
            self.clear_index = self.recording.cursor(self.elapsed) + 1
            self.draw_replay()
        else:
            self.live_points.clear()
            self.draw_live()

    def anchor_here(self):
        if self.recording:
            current = self.recording.positions[self.recording.cursor(self.elapsed)]
            if np.isfinite(current).all():
                self.view_offset = current.copy()
                self.plots.set_replay_data(self.recording, self.view_offset)
                self.clear_trail()
                self.watch.reset_camera()
            else:
                self.message("Choose a point with a valid pose to set the view origin.")
        else:
            self.reset_motion.set()
            self.live_pose = None
            self.clear_trail()
            self.watch.reset_camera()

    def pool_length_changed(self, _value):
        if self.recording:
            self.dirty = True
            self.draw_replay()
            if self.editing is not None:
                self.show_feedback(self.segments[self.editing])

    def mark_boundary(self, start):
        a, b = self.plots.region.getRegion()
        span = min(self.recording.duration, 1. / self.recording.report["target_hz"])
        if start:
            a = min(self.elapsed, self.recording.duration - span)
            b = max(b, a + span)
        else:
            b = max(span, self.elapsed)
            a = min(a, b - span)
        self.plots.region.setRegion((a, b))

    def update_range_text(self):
        a, b = self.plots.region.getRegion()
        self.range_label.setText(f"{clock_text(a)}  →  {clock_text(b)}")

    def message(self, msg):
        self.mark_message.setText(msg)
        self.mark_message.setVisible(bool(msg))

    def suggest_segment_id(self, _index=None):
        if self.editing is not None or not self.recording:
            return
        current = self.trial_id.text()
        if current and not re.fullmatch(r"(length|stroke|phase|other)-[0-9]+", current):
            return
        kind = self.segment_type.currentData()
        used = {s.trial_id for s in self.segments}
        number = next(i for i in range(1, len(used) + 2) if f"{kind}-{i:02d}" not in used)
        self.trial_id.setText(f"{kind}-{number:02d}")

    def new_segment(self):
        if not self.recording:
            return
        self.table.clearSelection()
        self.stroke_feedback.clear()
        self.editing = None
        self.trial_id.clear()
        self.suggest_segment_id()
        self.segment_label.setCurrentIndex(0)
        self.provenance.setCurrentIndex(0)
        start = min(self.elapsed, max(0, self.recording.duration - 1. / self.recording.report["target_hz"]))
        self.plots.region.setRegion((start, min(self.recording.duration, start + 5)))
        self.save_segment.setText("Add segment")
        self.remove_segment.setEnabled(False)
        self.message("")

    def store_segment(self):
        a, b = self.plots.region.getRegion()
        segment = Segment(self.recording.boundary(a), self.recording.boundary(b), self.segment_label.currentData(),
                          self.provenance.currentData(), self.trial_id.text().strip(), self.segment_type.currentData())
        kept = [item for i, item in enumerate(self.segments) if i != self.editing]
        try:
            self.recording.check_segment(segment, kept)
        except ValueError as error:
            self.message(str(error))
            return
        self.segments = sorted([*kept, segment], key=lambda item: item.start_us)
        self.dirty = True
        self.refresh_table()
        self.table.selectRow(self.segments.index(segment))
        self.message("Segment saved in this review. Save marks to keep it on disk.")

    def refresh_table(self):
        with QtC.QSignalBlocker(self.table):
            self.table.clearSelection()
            self.table.setRowCount(len(self.segments))
            for i, segment in enumerate(self.segments):
                for j, value in enumerate((segment.trial_id, segment.label.replace("_", " ").title(),
                                            f"{segment.seconds:.2f} s")):
                    cell = QtW.QTableWidgetItem(value)
                    cell.setToolTip(PROVENANCE[segment.source])
                    self.table.setItem(i, j, cell)
        self.plots.set_segments(self.recording, self.segments)
        self.export_button.setEnabled(bool(self.segments))

    def select_segment(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        self.editing = rows[0].row()
        item = self.segments[self.editing]
        self.trial_id.setText(item.trial_id)
        self.segment_type.setCurrentIndex(self.segment_type.findData(item.kind))
        self.segment_label.setCurrentIndex(self.segment_label.findData(item.label))
        self.provenance.setCurrentIndex(self.provenance.findData(item.source))
        a, b = self.recording.to_elapsed(item.start_us), self.recording.to_elapsed(item.end_us)
        self.plots.region.setRegion((a, b))
        self.pause()
        self.seek(a)
        self.show_feedback(item)
        self.save_segment.setText("Update segment")
        self.remove_segment.setEnabled(True)
        self.message("")

    def show_feedback(self, item):
        try:
            report = coach.explain(self.recording, item, self.segments)
            if item.kind == "stroke" and self.stroke_model is not None:
                try:
                    style = strokes.predict(self.stroke_model, self.recording, item)
                except ValueError as error:
                    self.stroke_feedback.setText(report + "\n" + str(error))
                    return
                seen = self.recording.report["raw_sha256"] in self.stroke_model["recordings"]
                scope = "training recording" if seen else "new recording"
                report += f"\nSuggested style: {style} ({scope})"
        except ValueError as error:
            report = str(error)
        self.stroke_feedback.setText(report)

    def export_coach_review(self):
        path = self.output_path("Export coach review", ".coach.txt", "Text (*.txt)")
        if path:
            try:
                coach.export(path, self.recording, self.segments)
                self.message(f"Saved the coach review to {Path(path).name}")
            except (OSError, ValueError) as error:
                self.message(str(error))

    def export_stroke_feedback(self):
        path = self.output_path("Export stroke feedback", ".feedback.csv", "CSV (*.csv)")
        if path:
            try:
                strokes.export_feedback(path, self.recording, self.segments, self.pool_length.value())
                self.message(f"Saved the stroke comparison to {Path(path).name}")
            except (OSError, ValueError) as error:
                self.message(str(error))

    def export_stroke_features(self):
        path = self.output_path("Export stroke features", ".strokes.csv", "CSV (*.csv)")
        if path:
            try:
                strokes.export_strokes(path, self.recording, self.segments)
                self.message(f"Saved stroke features to {Path(path).name}")
            except (OSError, ValueError) as error:
                self.message(str(error))

    def train_classifier(self):
        paths, _ = QtW.QFileDialog.getOpenFileNames(self, "Choose labeled stroke feature exports", "", "CSV (*.csv)")
        if not paths:
            return
        try:
            model = strokes.train(paths)
            path = self.output_path("Save stroke classifier", ".classifier.json", "Classifier (*.json)")
            if not path:
                return
            with new_output(path, encoding="utf-8") as stream:
                json.dump(model, stream, allow_nan=False)
            self.stroke_model = model
            self.message("Trained on " + ", ".join(f"{n} {k.lower()}" for k, n in model["counts"].items()))
            if self.editing is not None:
                self.show_feedback(self.segments[self.editing])
        except (OSError, ValueError) as error:
            self.message(str(error))

    def pick_classifier(self):
        path, _ = QtW.QFileDialog.getOpenFileName(self, "Load stroke classifier", "", "Classifier (*.json)")
        if path:
            try:
                self.stroke_model = strokes.load_model(path)
                self.message(f"Loaded {Path(path).name}")
                if self.editing is not None:
                    self.show_feedback(self.segments[self.editing])
            except (OSError, ValueError, TypeError) as error:
                self.message(str(error))

    def delete_segment(self):
        if self.editing is not None:
            del self.segments[self.editing]
            self.dirty = True
            self.refresh_table()
            self.new_segment()
            self.draw_replay()

    def load_marks(self):
        if not self.confirm_unsaved():
            return
        path, _ = QtW.QFileDialog.getOpenFileName(self, "Load marks", str(Path.home() / "Documents"),
                                                  "Review marks (*.json)")
        if path:
            try:
                self.segments, pool_length = read_review(path, self.recording)
                self.pool_length.setValue(pool_length)
                self.refresh_table()
                self.new_segment()
                self.dirty = False
            except (OSError, ValueError) as error:
                self.message(str(error))

    def save_marks(self):
        path = self.output_path("Save marks", ".marks.json", "Review marks (*.json)")
        if path:
            try:
                save_review(path, self.recording, self.segments, self.pool_length.value())
                self.dirty = False
                self.message(f"Saved {Path(path).name}")
            except (OSError, ValueError) as error:
                self.message(str(error))

    def export(self):
        segments = self.segments
        suffix = ".labeled.csv"
        if self.editing is not None and len(segments) > 1:
            dialog = QtW.QMessageBox(QtW.QMessageBox.Icon.Question, "Export labeled CSV",
                                     "Choose which marked segments to export.", parent=self)
            all_button = dialog.addButton("All marks", QtW.QMessageBox.ButtonRole.AcceptRole)
            current = dialog.addButton("Selected mark", QtW.QMessageBox.ButtonRole.ActionRole)
            dialog.addButton(QtW.QMessageBox.StandardButton.Cancel)
            dialog.exec()
            if dialog.clickedButton() is current:
                segments = [segments[self.editing]]
                suffix = f".{self.editing + 1:02d}.csv"
            elif dialog.clickedButton() is not all_button:
                return
        path = self.output_path("Export labeled CSV", suffix, "CSV (*.csv)")
        if path:
            try:
                export_segments(path, self.recording, segments)
                self.message(f"Exported {Path(path).name}")
            except (OSError, ValueError) as error:
                self.message(str(error))

    def output_path(self, title, suffix, file_filter):
        path, _ = QtW.QFileDialog.getSaveFileName(
            self, title, str(Path.home() / "Documents" / f'{self.recording.report["session_id"]}{suffix}'),
            file_filter, options=QtW.QFileDialog.Option.DontConfirmOverwrite)
        return path

    def dragEnterEvent(self, event):
        if any(url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() == ".bin"
               for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() == ".bin":
                self.load(url.toLocalFile())
                event.acceptProposedAction()
                break

    def closeEvent(self, event):
        if not self.confirm_unsaved():
            event.ignore()
            return
        self.stop_worker()
        self.timer.stop()
        event.accept()


def main():
    parser = argparse.ArgumentParser(description="Review a Swim IMU recording or a live watch stream.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--file", type=Path, help="Open a logger BIN file.")
    source.add_argument("--live", metavar="PORT", help="Connect to a XIAO running demo50.")
    source.add_argument("--bluetooth", action="store_true", help="Connect to a wireless logger.")
    source.add_argument("--example", action="store_true", help="Open the synthetic bench example.")
    parser.add_argument("--marks", type=Path, help="Open saved annotations for --file.")
    args = parser.parse_args()
    if args.marks and not args.file:
        parser.error("--marks requires --file")
    app = QtW.QApplication([])
    app.setApplicationName("Swim Review")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    view = ReviewWindow()
    view.show()
    if args.live:
        view.ports.setCurrentText(args.live)
        view.start_live(args.live)
    elif args.bluetooth:
        view.connect_bluetooth()
    elif args.file or args.example:
        view.load(args.file, args.marks)
    return app.exec()
