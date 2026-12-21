"""Elle seçilmiş gerçek site örnekleri üzerinde (meşru ve kimlik avı benzeri) koşuların phishing olasılığını yazdırır.

Kullanım: python scripts/check_sites.py runs/student_wide_L256_s42 [runs/...]
Not: bu liste küçük ve elle seçilmiştir; istatistiksel kanıt değil, gerçek-dünya duman testidir.
"""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phishlens.data import normalize_url  # noqa: E402
from phishlens.models import build_model  # noqa: E402
from phishlens.vocab import CharVocab  # noqa: E402

BENIGN = ["https://www.instagram.com/", "https://instagram.com", "https://mehmetalisahin.com.tr", "https://mehmetalisahin.com.tr/hakkimda",
    "https://work.mercor.com/home?tab=assessments", "https://www.google.com/search?q=a", "https://www.google.com/", "https://github.com/anthropics/claude-code",
    "https://en.wikipedia.org/wiki/Istanbul", "https://tr.wikipedia.org/wiki/T%C3%BCrkiye", "https://www.hurriyet.com.tr", "https://www.trendyol.com",
    "https://www.omu.edu.tr", "https://example.org", "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "https://www.linkedin.com/in/someone",
    "https://medium.com/@user/a-post-123abc", "https://www.facebook.com/", "https://accounts.google.com/signin", "https://mail.google.com/mail/u/0/#inbox"]
PHISH = ["http://www.paypal-secure-login.xyz/verify/account", "http://instagram-giris-dogrula.com/login", "http://192.0.2.7/bank/update-password.php",
    "https://secure-update-account.weebly.com/signin", "http://amazon.com.account-verify.top/ap/signin?id=83921", "https://sites.google.com/view/paypal-login",
    "http://instagram.com@evil.xyz/login"]

def load(run):
    res = json.loads((run / "result.json").read_text(encoding="utf-8")); cfg = res["config"]
    vocab = CharVocab.load(run / "vocab.json")
    m = build_model("teacher" if res["model"] == "teacher" else "student", vocab.size, cfg)
    m.load_state_dict(torch.load(run / "best.pt", map_location="cpu")); m.eval()
    return m, vocab, cfg["data"].get("normalize", "none")

def score(m, vocab, norm, urls):
    ids = torch.tensor(vocab.encode_batch([normalize_url(u, norm) for u in urls]))
    with torch.no_grad():
        return torch.softmax(m(ids), 1)[:, 1].tolist()

if __name__ == "__main__":
    runs = [Path(r) for r in sys.argv[1:]]
    models = [load(r) for r in runs]
    print(f"{'URL':62}" + "".join(f"{r.name[:22]:>24}" for r in runs))
    for title, urls in (("--- MEŞRU (düşük olmalı)", BENIGN), ("--- KİMLİK AVI BENZERİ (yüksek olmalı)", PHISH)):
        print(title)
        for u in urls:
            ps = [score(m, v, n, [u])[0] for m, v, n in models]
            print(f"{u[:60]:62}" + "".join(f"{p:24.3f}" for p in ps))
