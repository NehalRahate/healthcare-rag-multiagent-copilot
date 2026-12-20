"""Turn data/sample_clinical_note.txt into a real text PDF for upload tests.

No binary PDF is committed to the repo (UTF-8 snapshot constraint); run:

    python scripts/make_sample_pdf.py            # writes sample_clinical_note.pdf
    python scripts/make_sample_pdf.py out.pdf    # custom path

The writer below is a minimal, dependency-free PDF generator (one font,
wrapped text, correct xref table) — enough for pypdf to extract text.
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def make_pdf_bytes(text: str, lines_per_page: int = 42) -> bytes:
    lines: list[str] = []
    for paragraph in text.splitlines():
        lines.extend(textwrap.wrap(paragraph, width=92) or [""])
    pages = [lines[i:i + lines_per_page]
             for i in range(0, len(lines), lines_per_page)] or [[""]]

    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)  # 1-based object number

    font_id = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids = []
    for page_lines in pages:
        stream_lines = ["BT /F1 11 Tf 48 792 Td 14 TL"]
        for line in page_lines:
            escaped = (line.replace("\\", r"\\").replace("(", r"\(")
                       .replace(")", r"\)"))
            stream_lines.append(f"({escaped}) Tj T*")
        stream_lines.append("ET")
        stream = "\n".join(stream_lines).encode("latin-1", "replace")
        content_id = add(b"<< /Length %d >>\nstream\n%s\nendstream"
                         % (len(stream), stream))
        page_ids.append((content_id, None))  # page object added after Pages

    kids_placeholder = len(objects) + 1  # Pages object comes next
    page_obj_ids = []
    for content_id, _ in page_ids:
        page_obj_ids.append(add(
            b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 612 842] "
            b"/Contents %d 0 R /Resources << /Font << /F1 %d 0 R >> >> >>"
            % (kids_placeholder + len(page_ids), content_id, font_id)))
    pages_id = add(b"<< /Type /Pages /Kids [%s] /Count %d >>" % (
        b" ".join(b"%d 0 R" % pid for pid in page_obj_ids), len(page_obj_ids)))
    catalog_id = add(b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id)

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref_at = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += (b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n"
            % (len(objects) + 1, catalog_id, xref_at))
    return bytes(out)


def main() -> None:
    text = (ROOT / "data" / "sample_clinical_note.txt").read_text("utf-8")
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        ROOT / "sample_clinical_note.pdf")
    target.write_bytes(make_pdf_bytes(text))
    print(f"Wrote {target} ({target.stat().st_size} bytes). "
          "Upload it in the Django dashboard to test PDF prediction.")


if __name__ == "__main__":
    main()
