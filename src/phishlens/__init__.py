"""PhishLens: karakter tabanlı 1B CNN ve bilgi damıtma ile kimlik avı URL tespiti.

Modül haritası (kim sorumlu → docs/PLAN.md):
    utils.py       tohum, config, cihaz                         [hazır]
    metrics.py     makro-F1, PR-AUC, FPR, karmaşıklık matrisi    [hazır]
    efficiency.py  parametre, MB, CPU gecikmesi                 [hazır]
    data.py        temizlik, eTLD+1, gruplu bölme               [Mehmet]
    baseline.py    çoğunluk + TF-IDF/LR                         [Mehmet]
    vocab.py       karakter sözlüğü ve kodlama                  [Utku]
    models.py      TeacherCNN, StudentCNN                       [Mehmet: Teacher, Utku: Student]
    train.py       Dataset, eğitim döngüsü, erken durdurma      [Utku]
    distill.py     damıtma kaybı ve eğitimi                     [Utku]
    xai.py         Layer IG, 1B Grad-CAM                        [Utku]
"""

LABEL_PHISHING = 1
LABEL_LEGIT = 0
