"""O-07: rapor bölümlerini tek dosyada birleştirir (docs/rapor/rapor.md) ve istenirse PDF üretir.

Metin yalnızca bölüm dosyalarında düzenlenir; rapor.md elle değiştirilmez, bu betikle yeniden üretilir.
  - Taslak başlıkları ve durum notları atılır, kaynaklar sonda tek listede toplanır.
  - `<!-- tablo: ... -->` ve `<!-- sekil: yol | ... -->` işaretleri numaralı Tablo / Şekil başlığına çevrilir.
  - Sayı biçimi tekleştirilir: ondalık nokta, binlik boşluk (0.9976, %99.7, 114 306).

Kullanım:
  python scripts/build_report.py            # rapor.md
  python scripts/build_report.py --pdf      # + rapor.pdf (pip install markdown; Chrome/Edge gerekir)
"""
import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

DIR = Path(__file__).resolve().parents[1] / "docs" / "rapor"
PARTS = ["m15_giris_veri_yontem.md", "u15_sonuclar.md", "o06_sinirliliklar.md"]
RESULTS_HEAD = ("## 4. Sonuçlar\n\nAksi belirtilmedikçe tablolardaki sayılar **doğrulama** kümesindendir; test sayıları ayrıca "
                "\"Test\" diye belirtilir. Teste giren 11 koşu (`docs/final_runs.txt`) test sonuçlarına bakıldıktan sonra "
                "değiştirilmedi. §4.7 ve §4.8 ek analizdir.\n\n")
BROWSERS = ["msedge", "chrome", "google-chrome", "chromium",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]


def read_part(name: str) -> tuple[str, list[str]]:
    """Bölümün gövdesini (taslak başlığı ve durum notu olmadan) ve kaynak satırlarını döndürür."""
    text = (DIR / name).read_text(encoding="utf-8")
    text, _, refs = text.partition("## Kaynaklar (bu bölüm için)")
    lines = text.split("\n")[1:]
    while lines and (not lines[0].strip() or lines[0].startswith(">")):
        lines.pop(0)
    return "\n".join(lines).strip() + "\n", [r for r in refs.split("\n") if r.startswith("- ")]


def number_captions(text: str) -> str:
    n = {"Tablo": 0, "Şekil": 0}

    def table(m):
        n["Tablo"] += 1
        return f"{m[1]}**Tablo {n['Tablo']}.** {m[2]}\n"

    def figure(m):
        n["Şekil"] += 1
        return f"![Şekil {n['Şekil']}]({m[1]})\n\n**Şekil {n['Şekil']}.** {m[2]}"

    text = re.sub(r"^( *)<!-- tablo: (.+?) -->$", table, text, flags=re.M)
    return re.sub(r"^<!-- sekil: (\S+) \| (.+?) -->$", figure, text, flags=re.M)


def unify_numbers(text: str) -> str:
    """Kod parçalarına (`...`) ve bağlantılara dokunmadan sayı ayırıcılarını tekleştirir.
    1.000 oran sayılır (ör. FPR), bin değil."""
    def fix(s):
        s = re.sub(r"(?<![\d.,])(?!1\.000\b)([1-9]\d{0,2})((?:\.\d{3})+)(?![\d.,]*\d)", lambda m: m[1] + m[2].replace(".", "\u00a0"), s)
        return re.sub(r"(?<=\d),(?=\d)", ".", s)
    return "".join(p if i % 2 else fix(p) for i, p in enumerate(re.split(r"(`[^`]*`|<https?://[^>]+>|\]\([^)]*\)|arXiv:\S+)", text)))


def build() -> str:
    bodies, refs = [], []
    for name in PARTS:
        body, r = read_part(name)
        bodies.append(body)
        refs += r
    bodies[1] = RESULTS_HEAD + re.sub(r"^## (4\.\d)", r"### \1", bodies[1], flags=re.M)
    by_key = {re.sub(r"\W", "", r).lower(): r for r in refs}
    text = (DIR / "ozet.md").read_text(encoding="utf-8").strip() + "\n\n" + "\n".join(bodies)
    text += "\n## Kaynaklar\n\n" + "\n".join(by_key[k] for k in sorted(by_key)) + "\n"
    return "<!-- Bu dosya scripts/build_report.py ile üretilir; elle düzenlemeyin. -->\n\n" + unify_numbers(number_captions(text))


CSS = """@page{size:A4;margin:20mm 18mm} body{font:10.5pt/1.45 'Segoe UI',Arial,sans-serif;color:#111}
h1{font-size:18pt;line-height:1.25} h2{font-size:14pt;margin-top:1.6em} h3{font-size:12pt} h2,h3{break-after:avoid}
table{border-collapse:collapse;width:100%;font-size:8.5pt;margin:.3em 0 1em} th,td{border:1px solid #aaa;padding:3px 5px;text-align:left}
th{background:#eee} tr,img{break-inside:avoid} code{font:9pt Consolas,monospace;overflow-wrap:anywhere} p.cap{break-after:avoid;margin-bottom:.2em}
p.fig{break-after:avoid;text-align:center;margin-bottom:.2em} img{max-width:100%;max-height:95mm} a{color:inherit}"""


def write_pdf(text: str, out: Path) -> None:
    import markdown  # yalnızca --pdf için gerekli
    # python-markdown: listeden önce boş satır ve iç içe bloklarda 4 boşluk ister
    text = re.sub(r"^   (?=\S)", "    ", text, flags=re.M)
    text = re.sub(r"^(?!(?:[-|]|\d+\.) )(\S.*)\n(?=(?:- |1\. ))", r"\1\n\n", text, flags=re.M)
    text = re.sub(r"^(    \S.*)\n(?=\d+\. )", r"\1\n\n", text, flags=re.M)   # maddeler arası boşluk
    html = markdown.markdown(text, extensions=["tables", "sane_lists"])
    html = re.sub(r"<p>(?=<strong>Tablo \d)", '<p class="cap">', html)
    html = re.sub(r"<p>(?=<img )", '<p class="fig">', html)
    exe = next((shutil.which(b) or b for b in BROWSERS if shutil.which(b) or Path(b).exists()), None)
    if exe is None:
        raise SystemExit("PDF için Chrome veya Edge bulunamadı")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "rapor.html"
        page.write_text(f'<!doctype html><html lang="tr"><meta charset="utf-8"><base href="{DIR.as_uri()}/">'
                        f"<title>PhishLens raporu</title><style>{CSS}</style>{html}</html>", encoding="utf-8")
        subprocess.run([exe, "--headless", "--disable-gpu", f"--user-data-dir={tmp}/profil", "--no-pdf-header-footer",
                        f"--print-to-pdf={out}", page.as_uri()], check=True, capture_output=True, timeout=120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    report = build()
    (DIR / "rapor.md").write_text(report, encoding="utf-8", newline="\n")
    print("yazıldı:", DIR / "rapor.md")
    if a.pdf:
        write_pdf(report, DIR / "rapor.pdf")
        print("yazıldı:", DIR / "rapor.pdf")
