"""Rapor bölümlerini tek belgede birleştirir: docs/rapor/rapor.md ve docs/rapor/rapor.pdf.

    pip install markdown-it-py          # yalnızca bu betik için
    python scripts/build_report.py      # PDF için Chrome veya Edge gerekir

Metin bölüm dosyalarında düzenlenir; rapor.md elle değiştirilmez.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAPOR = ROOT / "docs" / "rapor"
PARTS = ["m15_giris_veri_yontem.md", "u15_sonuclar.md", "o06_sinirliliklar.md"]
BROWSERS = [
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "google-chrome",
    "chromium",
]
CSS = """
@page { size: A4; margin: 20mm 18mm 18mm; @bottom-center { content: counter(page); font: 9pt Calibri, sans-serif; } }
body { font: 10.5pt/1.45 Cambria, Georgia, serif; color: #111; }
h1 { font-size: 19pt; line-height: 1.25; text-align: center; margin: 0 0 6pt; }
h1 + p { text-align: center; margin-bottom: 18pt; }
h2 { font-size: 15pt; margin: 20pt 0 6pt; } h3 { font-size: 12pt; margin: 14pt 0 4pt; }
h1, h2, h3 { font-family: Calibri, sans-serif; break-after: avoid; }
p { margin: 5pt 0; } li { margin: 3pt 0; }
table { break-inside: avoid; border-collapse: collapse; width: 100%; margin: 8pt 0; font: 8.5pt/1.3 Calibri, sans-serif; }
th, td { border: 0.5pt solid #999; padding: 2.5pt 4pt; text-align: left; vertical-align: top; }
th { background: #eee; } tr { break-inside: avoid; } thead { display: table-header-group; }
code { font: 8.8pt Consolas, monospace; overflow-wrap: anywhere; }
figure { margin: 10pt auto; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 65mm; }
figcaption { font: 9pt Calibri, sans-serif; margin-top: 3pt; }
"""


def split_sources(text: str) -> tuple[str, list[str]]:
    """Dosya başlığını, durum notunu ve kaynak listesini ayırır; (gövde, kaynaklar) döndürür."""
    body, _, refs = text.partition("## Kaynaklar (bu bölüm için)")
    body = body[re.search(r"^## ", body, re.M).start():].strip()
    return body, [line for line in refs.strip().splitlines() if line.startswith("- ")]


def build_markdown() -> str:
    bodies, refs = [], []
    for name in PARTS:
        body, part_refs = split_sources((RAPOR / name).read_text(encoding="utf-8"))
        if name.startswith("u15"):
            body = "## 4. Sonuçlar\n\n" + re.sub(r"^## 4\.", "### 4.", body, flags=re.M)
        bodies.append(body)
        refs += [r for r in part_refs if r not in refs]
    front = (RAPOR / "on_bolum.md").read_text(encoding="utf-8").strip()
    main, sep, declaration = bodies[-1].partition("## 7. ")
    sources = "## Kaynaklar\n\n" + "\n".join(sorted(refs))
    return "\n\n".join([front, *bodies[:-1], main.strip(), (sep + declaration).strip(), sources]) + "\n"


def build_html(markdown: str) -> str:
    from markdown_it import MarkdownIt

    html = MarkdownIt("commonmark").enable("table").render(markdown)
    html = re.sub(
        r'<p><img src="([^"]+)" alt="([^"]+)" /></p>',
        lambda m: f'<figure><img src="{(RAPOR / m[1]).resolve().as_uri()}"><figcaption>{m[2]}</figcaption></figure>',
        html,
    )
    return f'<!doctype html><html lang="tr"><meta charset="utf-8"><title>PhishLens</title><style>{CSS}</style>{html}</html>'


def print_pdf(html: str, output: Path) -> None:
    browser = next((b for b in BROWSERS if Path(b).exists() or shutil.which(b)), None)
    if browser is None:
        sys.exit("PDF için Chrome ya da Edge bulunamadı; rapor.md yazıldı.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "rapor.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run(
            [browser, "--headless", "--disable-gpu", f"--user-data-dir={tmp}/profile", "--no-pdf-header-footer",
             f"--print-to-pdf={output}", page.as_uri()],
            check=True, timeout=120, capture_output=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-pdf", action="store_true", help="yalnızca rapor.md yaz")
    args = parser.parse_args()
    markdown = build_markdown()
    (RAPOR / "rapor.md").write_text(markdown, encoding="utf-8", newline="\n")
    if not args.no_pdf:
        print_pdf(build_html(markdown), RAPOR / "rapor.pdf")


if __name__ == "__main__":
    main()
