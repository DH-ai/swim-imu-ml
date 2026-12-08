"""Post-session comparisons for a coach reviewing marked wrist cycles."""
from collections import defaultdict

import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt

from swim_review import strokes
from tools.session_io import SWIM_LABELS


def review(rec, marks):
    lengths = [s for s in marks if s.kind == "length"]
    groups = defaultdict(list)
    rows = []
    for mark in sorted((s for s in marks if s.kind == "stroke"), key=lambda s: s.start_us):
        length = next((s.trial_id for s in lengths if s.start_us <= mark.start_us and mark.end_us <= s.end_us), "—")
        row = dict(mark=mark, length=length, elapsed=rec.to_elapsed(mark.start_us), spin=None)
        rows.append(row)
        try:
            window = strokes.crop(rec, mark)
            rates = np.linalg.norm(rec.gyro[window], axis=1)
            peak_index = int(np.argmax(rates))
            row["spin"] = float(rates[peak_index])
            row["peak_offset"] = (int(rec.t_us[window][peak_index]) - mark.start_us) / 1e6
        except ValueError as error:
            row["note"] = str(error)
            continue
        if mark.label in SWIM_LABELS and mark.source != "uncertain":
            groups[mark.label].append(row)
        else:
            row["note"] = "Confirm the style before comparing this cycle."
    insights = []
    for style, group in groups.items():
        if len(group) == 1:
            group[0]["note"] = "Mark another cycle of this style to compare rhythm."
            insights.append(f"{style.title()} has one usable cycle. Mark another for comparison.")
            continue
        first, last = group[0], group[-1]
        delta = last["mark"].seconds - first["mark"].seconds
        spin_delta = last["spin"] - first["spin"]
        timing = (f"the last cycle took {abs(delta):.2f} s {'longer' if delta > 0 else 'less'}"
                  if abs(delta) >= .01 else "the first and last cycles took the same time to 0.01 s")
        if abs(spin_delta) >= .1:
            speed = f"peak wrist rotation rate was {abs(spin_delta):.1f} °/s {'higher' if spin_delta > 0 else 'lower'} in the last"
        else:
            speed = "peak wrist rotation rate also matched to 0.1 °/s"
        insights.append(f"{style.title()} · {first['mark'].trial_id} to {last['mark'].trial_id} — {timing}. The {speed}.")
        for r in group:
            peers = [p["mark"].seconds for p in group if p is not r]
            gap = r["mark"].seconds - float(np.median(peers))
            if abs(gap) < .01:
                r["note"] = "Cycle time matches the other marked cycles’ median to 0.01 s. Compare where wrist rotation peaks within the cycle."
            else:
                direction = "longer" if gap > 0 else "shorter"
                r["note"] = (f"This cycle was {abs(gap):.2f} s {direction} than the median of the other marked "
                             f"{style.lower()} cycles. Replay the boundaries and check whether the rhythm changed.")
    return rows, insights


def show(parent):
    parent.pause()
    rec = parent.recording
    rows, insights = review(rec, parent.segments)
    dialog = W.QDialog(parent)
    dialog.setWindowTitle("Coach feedback")
    dialog.resize(810, 560)
    layout = W.QVBoxLayout(dialog)
    layout.setSpacing(10)
    def paragraph(text, role=""):
        label = W.QLabel(text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setObjectName(role)
        layout.addWidget(label)
        return label

    paragraph("Coach feedback", "title")
    origin = "Synthetic practice recording" if strokes.provenance(rec) == "synthetic" else "Device recording"
    paragraph(f"{origin}   ·   {rec.name}   ·   {len(rows)} marked strokes", "muted")
    if rows:
        paragraph("What changed during the recording", "heading")
        for line in insights:
            paragraph(line)
        if not insights:
            paragraph("Check the data quality and style labels below before comparing cycles.")
        paragraph("Select a stroke to inspect", "heading")
        table = W.QTableWidget(len(rows), 6)
        table.setHorizontalHeaderLabels(["Stroke", "Style", "Length", "Start (s)", "Cycle (s)", "Peak (°/s)"])
        table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        table.setAlternatingRowColors(True)
        for i, row in enumerate(rows):
            mark = row["mark"]
            values = [mark.trial_id, mark.label.title(), row["length"], f"{row['elapsed']:.2f}",
                      f"{mark.seconds:.2f}", "—" if row["spin"] is None else f"{row['spin']:.1f}"]
            for j, value in enumerate(values):
                table.setItem(i, j, W.QTableWidgetItem(value))
        layout.addWidget(table, 1)
        cue = paragraph("")
        def selected():
            i = table.currentRow()
            if i >= 0:
                r = rows[i]
                peak = (f"Fastest wrist rotation occurred {r['peak_offset']:.2f} s into the cycle. "
                        if "peak_offset" in r else "")
                cue.setText(peak + r["note"])
        table.currentCellChanged.connect(lambda *_: selected())
        table.selectRow(0)
        selected()
        button = W.QPushButton("Show selected stroke on timeline")
        def jump():
            item = rows[table.currentRow()]["mark"]
            dialog.accept()
            parent.table.selectRow(parent.segments.index(item))
            parent.select_segment()
            a, b = parent.recording.to_elapsed(item.start_us), parent.recording.to_elapsed(item.end_us)
            parent.plots.plots[0].setXRange(a, b, padding=.15)
        button.clicked.connect(jump)
        table.cellDoubleClicked.connect(lambda *_: jump())
        layout.addWidget(button)
    else:
        paragraph("This recording has no marked strokes yet.", "heading")
        paragraph("In the review panel choose Load marks to open matching annotations, or choose New → Stroke. "
                  "Mark two cycles of the same style using the same start and end landmark, then reopen Coach feedback.")
        layout.addStretch()
    close = W.QPushButton("Back to recording")
    close.clicked.connect(dialog.reject)
    layout.addWidget(close)
    dialog.exec()
