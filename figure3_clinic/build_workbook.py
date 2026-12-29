"""Regenerate in-clinic SupplementaryTable3, preserving other workbook content."""

from pathlib import Path
import re
from xml.sax.saxutils import escape
import zipfile

from build_supplementary_table_ephys import build_table

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "data" / "supplementary_tables_reference.xlsx"
OUTPUT = HERE / "supplementary_tables.xlsx"


def replace_cell(xml, address, value):
    """Replace only a cell's value, retaining its style and surrounding XML.

    Editing the ZIP member directly preserves Excel extensions and all unrelated
    sheets, charts, relationships, merged cells, and formatting byte for byte.
    """
    pattern = rf'<c\b([^>]*\br="{address}"[^>]*)>.*?</c>'

    def replacement(match):
        attrs = re.sub(r'\s+t="[^"]*"', '', match[1])
        if isinstance(value, str):
            return f'<c{attrs} t="inlineStr"><is><t>{escape(value)}</t></is></c>'
        return f'<c{attrs}><v>{value}</v></c>'

    xml, count = re.subn(pattern, replacement, xml, flags=re.DOTALL)
    if count != 1:
        raise ValueError(f"Expected one reference cell {address}; found {count}")
    return xml


def main():
    table = build_table()
    with zipfile.ZipFile(REFERENCE) as original:
        # In the supplied workbook sheet2 is SupplementaryTable3 (in-clinic).
        member = "xl/worksheets/sheet2.xml"
        xml = original.read(member).decode("utf-8")
        nr_counts = set(table.non_responder_n)
        r_counts = set(table.responder_n)
        if len(nr_counts) != 1 or len(r_counts) != 1:
            raise ValueError("Workbook headers require consistent group sizes")
        xml = replace_cell(xml, "C1", "Non-Responder\nPower [dB] mean ± std\nN=" + str(nr_counts.pop()))
        xml = replace_cell(xml, "D1", "Responder\nPower [dB] mean ± std\nN=" + str(r_counts.pop()))
        for row_number, row in enumerate(table.itertuples(index=False), start=2):
            for column, value in {
                "C": row.non_responder_mean_pm_std,
                "D": row.responder_mean_pm_std,
                "E": float(row.p_value),
                "F": float(row.q_value_bh),
                "G": float(row.hedges_g),
            }.items():
                xml = replace_cell(xml, f"{column}{row_number}", value)
        temporary = OUTPUT.with_suffix(".tmp")
        with zipfile.ZipFile(temporary, "w") as result:
            for entry in original.infolist():
                result.writestr(entry, xml.encode("utf-8") if entry.filename == member else original.read(entry.filename))
    temporary.replace(OUTPUT)
    print(f"Saved {OUTPUT}; regenerated SupplementaryTable3; preserved other sheets")


if __name__ == "__main__":
    main()
