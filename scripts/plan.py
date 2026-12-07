"""docs/tasks.yaml → docs/PLAN.md ve GitHub issue'ları.

  python scripts/plan.py md         # docs/PLAN.md'yi yeniden üret (tasks.yaml değişince)
  python scripts/plan.py issues     # etiket + milestone + issue'ları aç (gh CLI, repo yetkisi gerekir)
  python scripts/plan.py issues --dry-run
"""
import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OWNERS = {"M": ("Mehmet", "mehmetalisahingm"), "U": ("Utku", "Utkuuzun14"), "O": ("Ortak", None)}
LABELS = {"mehmet": "1f6feb", "utku": "d97706", "ortak": "6e40c9",
          "hafta-1": "c5def5", "hafta-2": "bfdadc", "hafta-3": "fef2c0", "hafta-4": "f9d0c4"}
GUN = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]


def load():
    return yaml.safe_load((ROOT / "docs/tasks.yaml").read_text(encoding="utf-8"))


def day(d) -> str:
    if d is None:
        return "Tarih yok"
    d = d if isinstance(d, dt.date) else dt.date.fromisoformat(str(d))
    return f"{d.day} Ara {GUN[d.weekday()]}"


def build_md(data) -> str:
    out = ["# PhishLens günlük planı (3–31 Aralık 2026)", "",
           "> Bu dosya `docs/tasks.yaml`'dan üretilir: `python scripts/plan.py md`. Elle düzenlemeyin.", "",
           "Her görev bir GitHub issue'su. Görev kodu = dal adı = commit öneki (ör. `M-03`).",
           "Varsayım: kişi başı günde ~2 saat. **Test kümesi config dondurulduktan sonra (O-04) tek seferlik açılır.**", ""]
    for w, ms in enumerate(data["milestones"], start=1):
        out += [f"## {ms['title']} (bitiş: {day(ms['due'])})", "",
                "| Tarih | Kod | Sorumlu | Görev | Bağımlılık |", "|---|---|---|---|---|"]
        for t in [t for t in data["tasks"] if t["week"] == w]:
            out.append(f"| {day(t['date'])} | **{t['id']}** | {OWNERS[t['owner']][0]} | {t['title']} | {t.get('depends', '')} |")
        out.append("")
    out += ["## Görev ayrıntıları", ""]
    for t in data["tasks"]:
        out += [f"### {t['id']}: {t['title']}",
                f"*{day(t['date'])} · {OWNERS[t['owner']][0]}*" + (f" · dosyalar: `{t['files']}`" if t.get("files") else ""), "",
                t["body"], "", "**Bitti sayılır:** " + " · ".join(t["done"]), ""]
    return "\n".join(out)


def gh(*args, dry=False, inp=None):
    if dry:
        print("gh", *args[:4], "…")
        return ""
    r = subprocess.run(["gh", *args], capture_output=True, text=True, input=inp)
    if r.returncode != 0 and "already_exists" not in r.stderr and "already exists" not in r.stderr:
        raise SystemExit(f"gh hata: {' '.join(args[:4])}\n{r.stderr}")
    return r.stdout


def api(path, method="GET", payload=None, dry=False):
    """Yalnızca REST (GraphQL'e gerek yok)."""
    if dry and method != "GET":
        print(method, path, (payload or {}).get("title", ""))
        return {}
    args = ["api", "-X", method, path] + (["--input", "-"] if payload is not None else [])
    out = gh(*args, inp=json.dumps(payload) if payload is not None else None)
    return json.loads(out) if out.strip() else {}


def create_issues(data, repo, dry):
    have_labels = {l["name"] for l in api(f"repos/{repo}/labels?per_page=100")}
    for name, color in LABELS.items():
        if name not in have_labels:
            api(f"repos/{repo}/labels", "POST", {"name": name, "color": color}, dry)
    existing = {m["title"]: m["number"] for m in api(f"repos/{repo}/milestones?state=all&per_page=100")}
    ms_num = {}
    for w, ms in enumerate(data["milestones"], start=1):
        if ms["title"] not in existing:
            existing[ms["title"]] = api(f"repos/{repo}/milestones", "POST",
                                        {"title": ms["title"], "due_on": f"{ms['due']}T20:59:00Z"}, dry).get("number")
        ms_num[w] = existing[ms["title"]]
    have = set()
    for page in range(1, 4):
        for i in api(f"repos/{repo}/issues?state=all&per_page=100&page={page}"):
            have.add(i["title"].split(" ")[0].strip("[]"))
    for t in data["tasks"]:
        if t["id"] in have:
            print(f"var: {t['id']}")
            continue
        who, login = OWNERS[t["owner"]]
        body = (f"**Tarih:** {day(t['date'])}  \n**Sorumlu:** {who}  \n"
                + (f"**Dosya(lar):** `{t['files']}`  \n" if t.get("files") else "")
                + (f"**Bağımlılık:** {t['depends']}  \n" if t.get("depends") else "")
                + f"\n### Yapılacak\n{t['body']}\n\n### Bitti sayılması için\n"
                + "".join(f"- [ ] {d}\n" for d in t["done"]) + "- [ ] PR açıldı ve diğer üye onayladı\n")
        payload = {"title": f"[{t['id']}] {day(t['date'])}: {t['title']}", "body": body,
                   "labels": [who.lower(), f"hafta-{t['week']}"], "milestone": ms_num[t["week"]],
                   "assignees": [login] if login else [OWNERS["M"][1], OWNERS["U"][1]]}
        r = api(f"repos/{repo}/issues", "POST", payload, dry)
        print(f"#{r.get('number', '?')} {t['id']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["md", "issues"])
    ap.add_argument("--repo", default="mehmetalisahingm/PhishLens")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    data = load()
    if a.cmd == "md":
        (ROOT / "docs/PLAN.md").write_text(build_md(data), encoding="utf-8")
        print("docs/PLAN.md yazıldı")
    else:
        create_issues(data, a.repo, a.dry_run)


if __name__ == "__main__":
    main()
