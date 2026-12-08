"""The shared 3D watch view and the elapsed-time pool schematic."""
from pathlib import Path
import math
import struct

import numpy as np
import pyqtgraph.opengl as gl
from PySide6 import QtCore as QtC, QtGui as QtG, QtWidgets as QtW

AXES = ("#ff6d79", "#70a9ff", "#58deb1")
ICE = "#55e7ef"
START_HALF = .125
CAD = Path(__file__).resolve().parents[1] / "mechanical" / "cad" / "generated"
STL_ROW = np.dtype([("normal", "<f4", (3,)), ("points", "<f4", (3, 3)), ("attr", "<u2")])


def read_mesh(path):
    blob = path.read_bytes()
    if len(blob) < 84:
        raise ValueError("Invalid STL")
    count, = struct.unpack_from("<I", blob, 80)
    if not count or len(blob) != 84 + count * STL_ROW.itemsize:
        raise ValueError("Expected binary STL")
    triangles = np.frombuffer(blob, dtype=STL_ROW, offset=84)["points"]
    if not np.all(np.isfinite(triangles)):
        raise ValueError("Invalid STL vertices")
    return triangles


def trail_segments(points, runs, limit=5000):
    if len(points) < 2:
        return np.empty((0, 3), dtype=np.float32)
    stride = max(1, (len(points) + limit - 1) // limit)
    if stride > 1:
        breaks = np.flatnonzero(runs[:-1] != runs[1:])
        ids = np.unique(np.r_[np.arange(0, len(points), stride), breaks, breaks + 1, len(points) - 1])
        points, runs = points[ids], runs[ids]
    valid = np.isfinite(points).all(axis=1)
    connected = valid[:-1] & valid[1:] & (runs[:-1] == runs[1:])
    return np.stack((points[:-1][connected], points[1:][connected]), axis=1).reshape(-1, 3).astype(np.float32)


class WatchView(gl.GLViewWidget):
    def __init__(self):
        super().__init__()
        self.setBackgroundColor("#0a1727")
        self.setMinimumHeight(280)
        self.setFocusPolicy(QtC.Qt.FocusPolicy.NoFocus)
        self.half = START_HALF
        self.auto_fit = True
        self.position = np.zeros(3)
        self.quaternion = None
        self.is_cad = True

        self.cube = self.add(gl.GLLinePlotItem(mode="lines", color=(.31, .49, .64, .48), antialias=True))
        self.grid = self.add(gl.GLLinePlotItem(mode="lines", color=(.25, .42, .57, .23), antialias=True))
        self.trail = self.add(gl.GLLinePlotItem(mode="lines", width=2, color=(.33, .91, .94, .95), antialias=True))
        self.axis_items = []
        for color, name in zip(AXES, "XYZ"):
            rgba = QtG.QColor(color).getRgbF()
            axis = self.add(gl.GLLinePlotItem(mode="lines", color=rgba, width=1.8, antialias=True))
            label = self.add(gl.GLTextItem(text=name, color=color, font=QtG.QFont("Menlo", 11, 700)))
            label.setDepthValue(100)
            self.axis_items.append((axis, label))
        self.axis_items.append((self.add(gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=8,
                                                              color=(.9, .95, 1., 1.))), None))
        self.origin = self.add(gl.GLTextItem(pos=(0, 0, 0), text="  0", color="#c3d6e7",
                                             font=QtG.QFont("Menlo", 9, 500)))
        self.origin.setDepthValue(100)
        self.meshes = self.watch_meshes()
        self.fit(START_HALF, reset_camera=True)
        self.set_pose(None, None)

    def add(self, item):
        self.addItem(item)
        return item

    def watch_meshes(self):
        try:
            body, lid = (read_mesh(CAD / f"{name}_DRAFT.stl") for name in ("body", "lid"))
            # The printable lid STL is laid flat; restore its FreeCAD assembly height.
            parts = [body, lid + [0, 0, body[:, :, 2].max() - lid[:, :, 2].min()]]
        except (OSError, ValueError):
            self.is_cad = False
            ends = np.array([[x, y, z] for x in (-.04, .04) for y in (-.025, .025) for z in (-.01, .01)])
            faces = np.asarray([[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4],
                                [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]])
            parts = [ends[faces[:, [[0, 1, 2], [2, 3, 0]]]].reshape(-1, 3, 3) * 1000]
        merged = np.concatenate(parts, axis=0)
        center = (merged.min(axis=(0, 1)) + merged.max(axis=(0, 1))) / 2
        self.watch_radius = np.linalg.norm((merged - center) / 1000, axis=-1).max()
        items = []
        for vertices, color in zip(parts, ((.17, .41, .60, 1.), (.36, .73, .83, 1.))):
            points = (vertices - center) / 1000
            items.append(self.add(gl.GLMeshItem(vertexes=points, color=color, shader="edgeHilight",
                                                smooth=False, drawEdges=False, glOptions="opaque")))
        return items

    def fit(self, half, reset_camera=False):
        old = self.half
        self.half = max(START_HALF, half)
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        edges = [(a, b) for a in range(8) for b in range(a + 1, 8)
                 if np.count_nonzero(corners[a] != corners[b]) == 1]
        self.cube.setData(pos=(corners[np.asarray(edges)].reshape(-1, 3) * self.half).astype(np.float32))
        ticks = np.linspace(-1, 1, 9)
        grid = [point for t in ticks for point in ((t, -1, 0), (t, 1, 0), (-1, t, 0), (1, t, 0))]
        self.grid.setData(pos=np.asarray(grid, np.float32) * self.half)
        for direction, (line, label) in zip(np.eye(3), self.axis_items):
            line.setData(pos=np.outer([-self.half, self.half], direction))
            label.setData(pos=direction * self.half * 1.03)
        aspect = min(1., max(.15, self.height() / max(1, self.width())))
        vertical_half_angle = math.atan(aspect * math.tan(math.radians(self.opts["fov"] / 2)))
        distance = 1.13 * math.sqrt(3) * self.half / math.sin(vertical_half_angle)
        if reset_camera:
            self.setCameraPosition(pos=QtG.QVector3D(), distance=distance, elevation=24, azimuth=-51)
        else:
            self.setCameraPosition(pos=QtG.QVector3D(),
                                   distance=max(distance, self.opts["distance"] * self.half / old))

    def set_pose(self, quaternion, position):
        self.position = np.zeros(3) if position is None else position
        self.quaternion = quaternion
        transform = QtG.QMatrix4x4()
        transform.translate(*map(float, self.position))
        if quaternion is not None:
            x, y, z, w = map(float, quaternion)
            transform.rotate(QtG.QQuaternion(w, x, y, z))
        # Keep the shape legible at pool-sized zoom levels. Its centre stays metric.
        transform.scale(max(1., .72 * self.half / START_HALF))
        for item in self.meshes:
            item.setTransform(transform)

    def set_frame(self, quaternion, position, points, runs):
        lines = trail_segments(points, runs)
        self.trail.setData(pos=lines)
        edge = max((np.abs(position).max() if position is not None else 0) + self.watch_radius,
                   np.abs(lines).max() if len(lines) else 0)
        if self.auto_fit and edge > .90 * self.half:
            self.fit(edge * 1.30)
        self.set_pose(quaternion, position)

    def show_axes(self, state):
        for line, label in self.axis_items:
            line.setVisible(state)
            if label is not None:
                label.setVisible(state)
        self.origin.setVisible(state)

    def show_cube(self, state):
        self.cube.setVisible(state)
        self.grid.setVisible(state)

    def reset_camera(self):
        edge = np.abs(self.position).max() + self.watch_radius
        if self.trail.pos is not None and len(self.trail.pos):
            edge = max(edge, np.abs(self.trail.pos).max())
        self.fit(edge * 1.15, reset_camera=True)
        self.set_pose(self.quaternion, self.position)

    def resizeGL(self, width, height):
        super().resizeGL(width, height)
        if self.auto_fit and self.meshes:
            self.fit(self.half)


class PoolView(QtW.QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(280)
        self.segments = []
        self.current_us = None
        self.pool_length = 25

    def set_frame(self, segments, current_us, pool_length):
        self.segments = segments
        self.current_us = current_us
        self.pool_length = pool_length
        self.update()

    def paintEvent(self, event):
        p = QtG.QPainter(self)
        p.setRenderHint(QtG.QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QtG.QColor("#0a1727"))
        width, height = self.width(), self.height()
        lane = QtC.QRectF(46, height * .36, max(24, width - 92), height * .29)
        p.setPen(QtG.QPen(QtG.QColor("#32607a"), 1.5))
        p.setBrush(QtG.QColor("#102d45"))
        p.drawRoundedRect(lane, 10, 10)
        p.setPen(QtG.QPen(QtG.QColor("#2e7185"), 1, QtC.Qt.PenStyle.DashLine))
        for offset in (.2, .8):
            y = lane.top() + lane.height() * offset
            p.drawLine(QtC.QPointF(lane.left() + 8, y), QtC.QPointF(lane.right() - 8, y))
        p.setFont(QtG.QFont("Menlo", 11))
        p.setPen(QtG.QColor("#bed5e5"))
        p.drawText(QtC.QPointF(lane.left(), lane.bottom() + 27), "0 m")
        p.drawText(QtC.QRectF(lane.right() - 100, lane.bottom() + 8, 100, 30),
                   QtC.Qt.AlignmentFlag.AlignRight | QtC.Qt.AlignmentFlag.AlignVCenter, f"{self.pool_length:g} m")
        lengths = [item for item in self.segments if item.kind == "length"]
        active = next(((i, item) for i, item in enumerate(lengths)
                       if self.current_us is not None and item.start_us <= self.current_us < item.end_us), None)
        msg = "Mark a length to preview it here" if not lengths else "Outside marked lengths"
        if active:
            index, item = active
            fraction = (self.current_us - item.start_us) / (item.end_us - item.start_us)
            if index % 2:
                fraction = 1 - fraction
            marker = QtC.QPointF(lane.left() + lane.width() * fraction, lane.center().y())
            p.setPen(QtG.QPen(QtG.QColor("#b1fff8"), 2))
            p.setBrush(QtG.QColor(ICE))
            p.drawEllipse(marker, 8, 8)
            msg = f"{item.trial_id}   /   {item.label.replace('_', ' ').title()}   /   {item.seconds:.2f} s"
        p.setFont(QtG.QFont("Helvetica Neue", 15, 600))
        p.setPen(QtG.QColor("#e8f2fc"))
        p.drawText(QtC.QRectF(15, lane.top() - 42, width - 30, 32), QtC.Qt.AlignmentFlag.AlignCenter, msg)
        p.setFont(QtG.QFont("Helvetica Neue", 11))
        p.setPen(QtG.QColor("#9db6cb"))
        p.drawText(QtC.QRectF(16, lane.bottom() + 55, width - 32, 33), QtC.Qt.AlignmentFlag.AlignHCenter,
                   "Schematic · progress follows time within each marked length")
