"""Regression checks against the supplied workbook and saved behavior run.

Run the pipeline first, then: python -m unittest discover -s src/tests -v
"""

from pathlib import Path as _PrivatePath
import sys as _private_sys
_private_sys.path.insert(0, str(_PrivatePath(__file__).resolve().parents[2]))
from publication_private_config import resolve as _private_text

from pathlib import Path
import struct
import unittest
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
BEHAVIOR = SRC / _private_text("behavior_analysis/preprocessed/madrs_cluster_proportion_scatter_exclude_{{PRIVATE_VALUE_019}}_{{PRIVATE_VALUE_020}}")


def cells(archive, member):
    strings = ["".join(node.itertext()) for node in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("s:si", NS)]
    result = {}
    for cell in ET.fromstring(archive.read(member)).findall(".//s:sheetData/s:row/s:c", NS):
        value = cell.find("s:v", NS)
        if cell.get("t") == "s":
            value = strings[int(value.text)]
        elif cell.get("t") == "inlineStr":
            value = "".join(cell.find("s:is", NS).itertext())
        else:
            value = value.text if value is not None else ""
        result[cell.get("r")] = value
    return result


class ReproductionTests(unittest.TestCase):
    def test_workbook_matches_reference_and_preserves_other_content(self):
        with zipfile.ZipFile(SRC / "data/supplementary_tables_reference.xlsx") as reference, zipfile.ZipFile(SRC / "supplementary_tables.xlsx") as output:
            self.assertEqual(output.testzip(), None)
            self.assertEqual(set(reference.namelist()), set(output.namelist()))
            member = "xl/worksheets/sheet2.xml"
            for name in reference.namelist():
                if name != member:
                    self.assertEqual(reference.read(name), output.read(name), name)
            before, after = cells(reference, member), cells(output, member)
            self.assertEqual(set(before), set(after))
            for address, value in before.items():
                with self.subTest(cell=address):
                    if address[0] in "EFG" and 2 <= int(address[1:]) <= 17:
                        self.assertAlmostEqual(float(value), float(after[address]), places=10)
                    else:
                        self.assertEqual(value, after[address])

    def test_behavior_matches_saved_run(self):
        for name in ("date_cluster_proportions.csv", "correlation_stats_with_correction.csv"):
            reference = pd.read_csv(SRC / "data/behavior" / ("reference_" + name))
            actual = pd.read_csv(BEHAVIOR / name)
            pd.testing.assert_frame_equal(actual, reference, check_exact=False, atol=1e-12, rtol=1e-12)
        stats = pd.read_csv(BEHAVIOR / "correlation_stats_with_correction.csv")
        self.assertTrue((stats.n_points == 16).all())
        frames = pd.read_parquet(SRC / "data/behavior/frame_clusters.parquet")
        self.assertEqual(len(frames), 177931)
        self.assertFalse(frames.date.isin([_private_text("{{PRIVATE_VALUE_019}}"), _private_text("{{PRIVATE_VALUE_020}}")]).any())
        self.assertTrue(np.isfinite(frames[["pc1", "pc2", "MADRS"]]).all().all())

    def test_expected_figures_exist(self):
        for path in (
            SRC / _private_text("figures/spectra_date_colorcoded_contacts_exclude_{{PRIVATE_VALUE_018}}.pdf"),
            SRC / _private_text("figures/supplementary_figure2_ephys_1_exclude_{{PRIVATE_VALUE_018}}_bh.pdf"),
            SRC / _private_text("figures/paper_figure_2_ephys_exclude_{{PRIVATE_VALUE_018}}.pdf"),
            BEHAVIOR / "madrs_vs_cluster_proportion_scatter.pdf",
        ):
            self.assertTrue(path.read_bytes().startswith(b"%PDF-"), str(path))
            self.assertGreater(path.stat().st_size, 1000)
        png = (BEHAVIOR / "pc1_pc2_scatter_by_cluster.png").read_bytes()
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        width, height = struct.unpack(">II", png[16:24])
        self.assertGreater(width, 1000)
        self.assertGreater(height, 1000)

    def test_saved_stimulation_annotations_cover_the_figure(self):
        table = pd.read_csv(SRC / "data/visit_annotations.csv", keep_default_na=False).set_index("date")
        self.assertEqual(len(table), 12)
        self.assertEqual(table.loc[_private_text("{{PRIVATE_VALUE_023}}"), "left_stim"], "3.5 mA/90 µs/2a-c")
        self.assertEqual(table.loc[_private_text("{{PRIVATE_VALUE_025}}"), "left_stim"], "4.4 mA/120 µs/1a-c,2a-c")
        self.assertEqual(table.loc[_private_text("{{PRIVATE_VALUE_025}}"), "right_sensing"], "NA")
        self.assertNotIn(_private_text("{{PRIVATE_VALUE_022}}"), table.index)
        self.assertNotIn(_private_text("{{PRIVATE_VALUE_026}}"), table.index)


if __name__ == "__main__":
    unittest.main()
