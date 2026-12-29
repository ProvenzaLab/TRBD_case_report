"""Native Illustrator export from SVG, with a saved-text editability check."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree


def _find_illustrator() -> Path | None:
    """Locate the desktop app without requiring a particular release year."""
    if sys.platform != "darwin":
        return None
    for root in (Path("/Applications"), Path.home() / "Applications"):
        candidates = sorted(root.glob("Adobe Illustrator*/Adobe Illustrator.app"))
        candidates.append(root / "Adobe Illustrator.app")
        for candidate in reversed(candidates):
            if candidate.is_dir():
                return candidate
    return None


def _svg_texts(svg_path: Path) -> list[str]:
    """Read the actual editable SVG text, not label paths or a raster image."""
    root = ElementTree.parse(svg_path).getroot()
    texts = {
        re.sub(r"\s+", " ", "".join(node.itertext())).strip()
        for node in root.iter("{http://www.w3.org/2000/svg}text")
    }
    texts.discard("")
    if not texts:
        raise ValueError("Illustrator export requires an SVG containing live text.")
    return sorted(texts)


def _javascript(svg_path: Path, staging_path: Path, ai_path: Path) -> str:
    """Save through Illustrator, then reopen and verify all source text labels."""
    expected = json.dumps(_svg_texts(svg_path), ensure_ascii=True)
    return f"""
    (function () {{
        var source = new File({json.dumps(str(svg_path.resolve()))});
        var staging = new File({json.dumps(str(staging_path.resolve()))});
        var destination = new File({json.dumps(str(ai_path.resolve()))});
        var expected = {expected};
        var doc = null;
        function verifyText(document) {{
            var actual = {{}};
            for (var i = 0; i < document.textFrames.length; i++) {{
                var text = document.textFrames[i].contents;
                actual[text.replace(/\\s+/g, " ").replace(/^ | $/g, "")] = true;
            }}
            for (var j = 0; j < expected.length; j++) {{
                if (!actual[expected[j]]) {{
                    throw new Error("Editable text was not preserved: " + expected[j]);
                }}
            }}
        }}
        for (var k = 0; k < app.documents.length; k++) {{
            var openPath = null;
            try {{ openPath = app.documents[k].fullName.fsName; }} catch (_) {{}}
            if (openPath === source.fsName || openPath === destination.fsName) {{
                throw new Error(
                    "Close the figure in Illustrator before regenerating it.");
            }}
        }}
        var previousInteraction = app.userInteractionLevel;
        try {{
            app.userInteractionLevel = UserInteractionLevel.DONTDISPLAYALERTS;
            doc = app.open(source, DocumentColorSpace.RGB);
            verifyText(doc);
            var options = new IllustratorSaveOptions();
            options.pdfCompatible = true;
            options.compressed = true;
            options.embedLinkedFiles = true;
            doc.saveAs(staging, options);
            doc.close(SaveOptions.DONOTSAVECHANGES);
            doc = null;
            doc = app.open(staging);
            verifyText(doc);
            var result = '{{"text_frames":' + doc.textFrames.length +
                ',"verified_labels":' + expected.length +
                ',"width_pt":' + doc.width + ',"height_pt":' + doc.height + '}}';
            doc.close(SaveOptions.DONOTSAVECHANGES);
            doc = null;
            return result;
        }} finally {{
            if (doc !== null) {{ doc.close(SaveOptions.DONOTSAVECHANGES); }}
            app.userInteractionLevel = previousInteraction;
        }}
    }})();
    """


def _applescript_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def export_illustrator(svg_path: Path) -> Path | None:
    """Export a genuine AI file on macOS when Illustrator is installed.

    Existing output is replaced only after the new AI has been saved, reopened,
    and checked for editable text. Unrelated open documents are not modified.
    On other systems the normal editable SVG/PDF outputs remain available.
    """
    application = _find_illustrator()
    if application is None:
        print("[AI skipped] Native .ai export requires Adobe Illustrator on macOS.")
        return None

    ai_path = svg_path.with_suffix(".ai")
    with tempfile.TemporaryDirectory(
        prefix=".illustrator-", dir=svg_path.parent
    ) as tmp:
        staging_path = Path(tmp) / ai_path.name
        javascript = _javascript(svg_path, staging_path, ai_path)
        script = (
            "with timeout of 120 seconds\n"
            f"tell application {_applescript_string(str(application))}\n"
            f"do javascript {_applescript_string(javascript)}\n"
            "end tell\nend timeout\n"
        )
        try:
            result = subprocess.run(
                ["/usr/bin/osascript", "-"],
                input=script,
                text=True,
                capture_output=True,
                timeout=130,
                check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            detail = getattr(error, "stderr", None) or str(error)
            if isinstance(detail, bytes):
                detail = detail.decode(errors="replace")
            raise RuntimeError(
                "Illustrator export failed; PDF/SVG/TIFF remain saved. "
                "Allow macOS Automation access if prompted. " + detail.strip()
            ) from error
        report = json.loads(result.stdout.strip())
        if report["text_frames"] == 0 or not staging_path.is_file():
            raise RuntimeError(
                "Illustrator did not produce a verified editable AI file."
            )
        staging_path.replace(ai_path)

    print(f"[saved] {ai_path}")
    print(
        f"[AI text] {report['text_frames']} editable text objects; "
        f"{report['verified_labels']} source labels verified after reopening"
    )
    return ai_path
