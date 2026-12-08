"""Post-session comparisons for a coach reviewing marked wrist cycles."""
from collections import defaultdict

import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt

from swim_review import strokes
from tools.session_io import SWIM_LABELS, new_output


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



def explain(rec, mark, marks):
    """Describe the evidence available for one manually marked interval."""
    try:
        m = strokes.measurements(rec, mark)
    except ValueError as error:
        return (f"The readings in {mark.trial_id} cannot support a continuous movement comparison. "
                f"{error} Review the trace and adjust the interval or exclude it from the comparison.")
    c = strokes.context(mark, marks, 25)
    start = rec.to_elapsed(mark.start_us)
    paragraphs = [
        f"{mark.trial_id} starts {start:.2f} seconds into the recording and lasts {mark.seconds:.2f} seconds."
    ]
    if "length_id" in c:
        paragraphs[0] += f" It begins {c['seconds_into_length']:.2f} seconds into {c['length_id']}."
    if mark.kind == "stroke":
        paragraphs[0] += f" This corresponds to {60 / mark.seconds:.1f} marked wrist cycles per minute."
        peers = []
        for item in marks:
            if (item != mark and item.kind == "stroke" and item.label == mark.label
                    and item.source != "uncertain" and item.label in SWIM_LABELS):
                try:
                    strokes.crop(rec, item)
                    peers.append(item.seconds)
                except ValueError:
                    continue
        if mark.label in SWIM_LABELS and mark.source != "uncertain" and peers:
            delta = mark.seconds - float(np.median(peers))
            if abs(delta) < .01:
                paragraphs[0] += " Its duration matches the median of the other usable marked cycles of this style to one hundredth of a second."
            else:
                paragraphs[0] += (f" It is {abs(delta):.2f} seconds {'longer' if delta > 0 else 'shorter'} than "
                                  "the median of the other usable marked cycles of this style.")
        else:
            paragraphs[0] += " Confirm the style and mark another usable cycle of the same style to compare rhythm."

    if "roll_span_deg" in m:
        paragraphs.append(
            f"During this interval, relative roll spans {m['roll_span_deg']:.1f} degrees, "
            f"pitch spans {m['pitch_span_deg']:.1f} degrees and yaw spans {m['yaw_span_deg']:.1f} degrees. "
            "These describe rotation around the reference axes established by the filter. "
            "Use the 3D replay to compare the motion with another stroke taken with the same mounting and reference.")
    else:
        paragraphs.append("The filter has no continuous orientation estimate for this interval. "
                          "Review the raw signals and the stationary reference before interpreting wrist angles.")

    window = strokes.crop(rec, mark)
    rates = np.linalg.norm(rec.gyro[window], axis=1)
    peak_offset = (int(rec.t_us[window][int(np.argmax(rates))]) - mark.start_us) / 1e6
    paragraphs.append(
        f"The wrist rotated fastest {peak_offset:.2f} seconds after this interval began, "
        f"reaching {m['peak_gyro_dps']:.1f} degrees per second. "
        f"The largest acceleration magnitude was {m['peak_accel_g']:.2f} g, including gravity. "
        "Replay this moment to check where the change in motion occurs.")

    position = rec.positions[window]
    if np.isfinite(position).all() and "roll_span_deg" in m:
        spans = np.ptp(position, axis=0)
        paragraphs.append(
            f"The estimated displacement spans {spans[0]*100:.1f} centimetres along X, "
            f"{spans[1]*100:.1f} along Y and {spans[2]*100:.1f} vertically along Z. "
            "Integration drift can change these values. Use the path to inspect the estimated motion, "
            "and use an independent reference for hand depth, wrist speed or position in the pool.")
    else:
        paragraphs.append("A continuous displacement estimate is unavailable here. "
                          "Use the raw motion signals for this interval.")

    phases = sorted((s for s in marks if s.kind == "phase" and
                     mark.start_us <= s.start_us and s.end_us <= mark.end_us), key=lambda s: s.start_us)
    if phases:
        paragraphs.append("The manually marked parts of this interval are " + ", ".join(
            f"{s.trial_id}, lasting {s.seconds:.2f} seconds and starting {(s.start_us-mark.start_us)/1e6:.2f} seconds in"
            for s in phases) + ". Select a phase in the review panel to inspect its own motion.")
    elif mark.kind != "phase":
        paragraphs.append("Mark entry, pull or recovery intervals if you want feedback on those specific parts. "
                          "A wrist-rotation peak alone does not establish when the fingertips entered the water.")
    paragraphs.append("For the coach, replay the fastest-rotation moment and compare it with a cycle of the same "
                      "style using consistent boundaries. Any change in form or fatigue needs confirmation from observation.")
    return "\n\n".join(paragraphs)


def overview(rec, marks):
    rows, insights = review(rec, marks)
    paragraphs = [f"The recording contains {len(rows)} marked wrist cycles."]
    if strokes.provenance(rec) == "synthetic":
        paragraphs[0] = "This practice recording contains generated motion. " + paragraphs[0]
    paragraphs.extend(insights)
    groups = defaultdict(list)
    for r in rows:
        if r["spin"] is not None and r["mark"].source != "uncertain" and r["mark"].label in SWIM_LABELS:
            groups[r["mark"].label].append(r)
    for style, group in groups.items():
        by_length = defaultdict(list)
        for r in group:
            if r["length"] != "—":
                by_length[r["length"]].append(r)
        ordered = list(by_length.items())
        if len(ordered) >= 2:
            (first_id, first), (last_id, last) = ordered[0], ordered[-1]
            first_time = np.median([r["mark"].seconds for r in first])
            last_time = np.median([r["mark"].seconds for r in last])
            paragraphs.append(
                f"For {style.lower()}, the median marked cycle lasted {first_time:.2f} seconds in {first_id} "
                f"and {last_time:.2f} seconds in {last_id}. Compare the traces to investigate changes in rhythm.")
    if not rows:
        paragraphs.append("Load matching marks or mark individual strokes to begin the review.")
    elif not insights:
        paragraphs.append("Check the quality of the readings and confirm style labels before comparing cycles.")
    if not any(len({r["length"] for r in g if r["length"] != "—"}) >= 2 for g in groups.values()):
        paragraphs.append("Mark the same style on another length to compare changes across the swim.")
    paragraphs.append("Technique grades, efficiency percentages and haptic cues need validated criteria. "
                      "The comparisons here help a coach choose moments to review.")
    return "\n\n".join(paragraphs)


def export(path, rec, marks):
    with new_output(path, encoding="utf-8") as stream:
        stream.write(f"Coach review of {rec.name}\n\n")
        stream.write(overview(rec, marks) + "\n")
        for mark in sorted((s for s in marks if s.kind == "stroke"), key=lambda s: s.start_us):
            stream.write("\n" + explain(rec, mark, marks) + "\n")

def show(parent):
    parent.pause()
    rec = parent.recording
    rows, insights = review(rec, parent.segments)
    dialog = W.QDialog(parent)
    dialog.setWindowTitle("Coach feedback")
    dialog.resize(850, 740)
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
        summary = W.QTextBrowser()
        summary.setPlainText(overview(rec, parent.segments))
        summary.setMinimumHeight(125)
        layout.addWidget(summary, 1)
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
        cue = W.QTextBrowser()
        cue.setMinimumHeight(180)
        layout.addWidget(cue, 2)
        def selected():
            i = table.currentRow()
            if i >= 0:
                cue.setPlainText(explain(rec, rows[i]["mark"], parent.segments))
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
