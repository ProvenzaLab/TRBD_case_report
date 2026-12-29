#!/usr/bin/env python3
"""Create a one-page TRBD001 clinical and NBU timeline PDF.

Uses only the Python standard library. Clinical visit dates and scores are read
from the workbook; NBU windows are the subject/channel/date rows supplied with
the request (duplicate channels on a visit are combined into one date range).
"""
from __future__ import annotations

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[2]))
from publication_private_config import resolve as _private_text

import math
import re
import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
WORKBOOK = HERE / _private_text("DBS in TRBD Clinical Outcomes Master Database (all subjects)v.2 {{PRIVATE_VALUE_001}}.xlsx")
OUTPUT = HERE / "TRBD001_clinical_NBU_timeline.pdf"
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
SURGERY_DATE = None

# Individual NBU recording dates shown in the supplied folder list, labeled
# with their requested study time points.
NBU_VISITS = [
    _private_text("{{PRIVATE_VALUE_002}}"), _private_text("{{PRIVATE_VALUE_003}}"), _private_text("{{PRIVATE_VALUE_004}}"), _private_text("{{PRIVATE_VALUE_005}}"),
    _private_text("{{PRIVATE_VALUE_006}}"), _private_text("{{PRIVATE_VALUE_007}}"), _private_text("{{PRIVATE_VALUE_008}}"), _private_text("{{PRIVATE_VALUE_009}}"),
]


def workbook_rows(path: Path):
    """Read TRBD001 rows 5, 14, and the row explicitly labeled YMRS."""
    with zipfile.ZipFile(path) as zf:
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        relmap = {x.attrib["Id"]: x.attrib["Target"] for x in rels}
        sheet = next(s for s in wb.find("m:sheets", NS) if s.attrib["name"] == "TRBD001")
        target = relmap[sheet.attrib["{" + NS["r"] + "}id"]]
        target = target.lstrip("/") if target.startswith("/") else "xl/" + target
        shared = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.findall(".//m:t", NS))
                      for si in ss.findall("m:si", NS)]
        root = ET.fromstring(zf.read(target))
        rows = {}
        for row in root.findall(".//m:sheetData/m:row", NS):
            rid = int(row.attrib["r"])
            if rid not in (5, 14, 15, 16):
                continue
            values = {}
            for cell in row.findall("m:c", NS):
                ref = cell.attrib["r"]
                col = re.match(r"[A-Z]+", ref).group(0)
                v = cell.find("m:v", NS)
                value = v.text if v is not None else None
                if value is not None and cell.attrib.get("t") == "s":
                    value = shared[int(value)]
                values[col] = value
            rows[rid] = values

    # Select the row by its workbook label: row 15 is Hamilton Anxiety, and
    # YMRS is row 16 in this workbook version.
    ymrs_row = next((r for r in (15, 16)
                     if "Young Mania Rating Scale" in str(rows.get(r, {}).get("A", ""))), None)
    if ymrs_row is None:
        raise ValueError("Could not find the Young Mania Rating Scale row in TRBD001")
    epoch = date(int(_private_text('{{PRIVATE_VALUE_010}}')), 12, 30)
    dates, madrs, ymrs = [], [], []
    for col, raw_date in rows[5].items():
        if col == "A" or not raw_date:
            continue
        try:
            visit_date = epoch + timedelta(days=float(raw_date))
        except (TypeError, ValueError):
            continue
        m, y = rows[14].get(col), rows[ymrs_row].get(col)
        if m in (None, "") and y in (None, ""):
            continue
        dates.append(visit_date)
        madrs.append(float(m) if m not in (None, "") else None)
        ymrs.append(float(y) if y not in (None, "") else None)
    surgery = epoch + timedelta(days=float(rows[5]["D"]))
    activation = epoch + timedelta(days=float(rows[5]["F"]))
    return surgery, activation, dates, madrs, ymrs


class PDF:
    """Small vector PDF writer, keeping the output dependency-free."""
    def __init__(self, width=396, height=256):
        self.width, self.height, self.ops = width, height, []
        self.scale = width / 1224

    def line(self, x1, y1, x2, y2, color=(0, 0, 0), width=1):
        s = self.scale
        self.ops.append(f"{color[0]} {color[1]} {color[2]} RG {width*s:.2f} w {x1*s:.2f} {y1*s:.2f} m {x2*s:.2f} {y2*s:.2f} l S")

    def polygon(self, pts, color):
        p = " m ".join(f"{x*self.scale:.2f} {y*self.scale:.2f}" for x, y in pts)
        self.ops.append(f"{color[0]} {color[1]} {color[2]} rg {p} h f")

    def text(self, x, y, value, size=5, color=(0, 0, 0), angle=0):
        value = str(value).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        a = math.radians(angle)
        ca, sa = math.cos(a), math.sin(a)
        self.ops.append(f"BT /F1 {size} Tf {color[0]} {color[1]} {color[2]} rg {ca:.5f} {sa:.5f} {-sa:.5f} {ca:.5f} {x*self.scale:.2f} {y*self.scale:.2f} Tm ({value}) Tj ET")

    def arrow_down(self, x, top, bottom, color, width=1):
        self.line(x, top, x, bottom + 4, color, width)
        self.polygon([(x, bottom), (x - 3, bottom + 5), (x + 3, bottom + 5)], color)

    def save(self, path):
        stream = "\n".join(self.ops).encode("latin-1", "replace")
        objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
                   b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                   f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width} {self.height}] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>".encode(),
                   b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
                   b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"]
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for i, obj in enumerate(objects, 1):
            offsets.append(len(out)); out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
        xref = len(out)
        out += f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode()
        for offset in offsets[1:]: out += f"{offset:010d} 00000 n \n".encode()
        out += f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
        path.write_bytes(out)


def milestone(day):
    """Name the nearest standard visit interval relative to DBS activation."""
    if day == 0: return "Day 0"
    if abs(day) <= 1: return f"Day {day:+d}".replace("+", "")
    if abs(day) <= 21:
        week = max(1, round(abs(day) / 7))
        return f"Week {'-' if day < 0 else ''}{week}"
    months = round(day / 30.4375)
    if months <= -2: return f"Month {months}"
    if months >= 12: return f"Year {round(months / 12)}"
    return f"Month {months}"


def make_plot(path=WORKBOOK, output=OUTPUT):
    surgery, activation, dates, madrs, ymrs = workbook_rows(path)
    day_zero = activation - timedelta(days=1)
    all_dates = dates + [date.fromisoformat(d) for d in NBU_VISITS]
    offsets = [(d - day_zero).days for d in all_dates]
    xmin = math.floor((min(offsets) - 15) / 30) * 30
    xmax = math.ceil((max(offsets) + 15) / 30) * 30
    left, right = 58, 1170
    xscale = (right - left) / (xmax - xmin)
    X = lambda d: left + ((d - day_zero).days - xmin) * xscale
    p = PDF()
    black, gray, red, blue, purple = (0, 0, 0), (.62, .62, .62), (.94, .16, .12), (.05, .38, .72), (.72, .15, .62)

    # Score trends use the same horizontal day scale as the timeline below.
    p.text(58, 744, "TRBD001 | Clinical scores and NBU recording windows", 5)
    p.text(58, 728, "Scores from TRBD001 workbook: MADRS (row 14) and YMRS (row 16, labeled in workbook).", 5)
    plot_bottom, plot_top = 470, 680
    for score, color, label, offset in ((madrs, blue, "MADRS", 0), (ymrs, red, "YMRS", 10)):
        pts = []
        for dt, val in zip(dates, score):
            if val is not None:
                x = X(dt); y = plot_bottom + val / 45 * (plot_top - plot_bottom)
                pts.append((x, y, dt, val))
        for a, b in zip(pts, pts[1:]): p.line(a[0], a[1], b[0], b[1], color, 1.15)
        for x, y, dt, val in pts:
            p.polygon([(x, y + 2.1), (x + 2.1, y), (x, y - 2.1), (x - 2.1, y)], color)
        p.line(87, plot_top + 9 - offset, 101, plot_top + 9 - offset, color, 1.3)
        p.text(104, plot_top + 7 - offset, label, 5, color)
    for val in (0, 10, 20, 30, 40):
        y = plot_bottom + val / 45 * (plot_top - plot_bottom)
        p.text(43, y - 1.5, val, 5)
    p.text(24, 558, "Score", 5, angle=90)
    for dt, m, yv in zip(dates, madrs, ymrs):
        if m is not None:
            x = X(dt); yy = plot_bottom + m / 45 * (plot_top - plot_bottom)
            p.text(x + 2, yy + 3, str(int(m)), 5, blue)
        if yv is not None:
            x = X(dt); yy = plot_bottom + yv / 45 * (plot_top - plot_bottom)
            p.text(x + 2, yy - 6, str(int(yv)), 5, red)

    # Study axis and surgery marker.
    axis_y = 298
    p.line(left, axis_y, right, axis_y, black, 1.5)
    p.polygon([(right + 8, axis_y), (right - 1, axis_y + 4), (right - 1, axis_y - 4)], black)
    p.text(480, 272, "Study Day (0 = DBS OFF)", 5)
    tick_step = 60
    first_tick = math.ceil(xmin / tick_step) * tick_step
    for d in range(first_tick, xmax + 1, tick_step):
        x = X(day_zero + timedelta(days=d))
        p.line(x, axis_y - 4, x, axis_y + 4, black, .8)
        p.text(x - 5, axis_y - 15, d, 5)
    p.text(left, axis_y + 7, "Pre-surgery", 5)
    sx = X(surgery)
    p.line(sx, 237, sx, 454, purple, 1.4)
    p.text(sx + 3, 452, f"DBS surgery  {surgery.isoformat()}", 5, purple, 55)

    # Clinical visit dates are indicated by gray arrows, without date labels.
    for dt in dates:
        x = X(dt)
        p.arrow_down(x, 424, axis_y + 2, gray, .8)

    # Each requested NBU date gets its own red arrow and phase label.
    label_positions = [-35, -55, 25, 58, 92, -26, 12, 46]
    for i, visit_s in enumerate(NBU_VISITS):
        visit = date.fromisoformat(visit_s)
        x = X(visit)
        label_x = x + label_positions[i]
        label_y = 369 if i % 2 == 0 else 342
        p.arrow_down(x, 385, axis_y + 2, red, 1)
        p.text(label_x, label_y, milestone((visit - day_zero).days), 5, red, 52)

    p.text(58, 62, "Gray arrows: clinical visits.  Red arrows: NBU dates labeled by study time point.", 5)
    p.text(58, 43, "DBS OFF / Day 0: " + day_zero.isoformat() + "; DBS ON / Day 1: " + activation.isoformat() + "; surgery: " + surgery.isoformat() + ".", 5)
    p.line(860, 730, 872, 730, gray, 1)
    p.polygon([(872, 730), (868, 733), (868, 727)], gray)
    p.text(876, 728, "Clinical visit", 5, gray)
    p.line(1000, 730, 1012, 730, red, 1.5)
    p.polygon([(1012, 730), (1008, 733), (1008, 727)], red)
    p.text(1016, 728, "Clinical visit + NBU visit", 5, red)
    p.save(output)
    return day_zero, len(dates), output


if __name__ == "__main__":
    workbook = Path(sys.argv[1]) if len(sys.argv) > 1 else WORKBOOK
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else OUTPUT
    day_zero_date, n_visits, pdf = make_plot(workbook, output)
    print(f"Wrote {pdf} ({n_visits} clinical visits; DBS OFF/day 0 {day_zero_date})")
