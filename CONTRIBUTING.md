# Çalışma kuralları

İki kişiyiz, kurallar basit ama **her gün** uygulanır.

## Günlük akış

1. Güne başlarken: `git checkout main && git pull`
2. Görevin için dal aç: `git checkout -b m03-group-split` (görev kodu + kısa ad)
3. Kodu yaz, testini geçir: `pytest tests/test_data.py -v`
4. Commit: `git commit -m "M-03: group_split StratifiedGroupKFold ile"`
5. Push + PR: `git push -u origin m03-group-split`, GitHub'da PR aç, açıklamaya `Closes #<issue>` yaz
6. **Diğer kişi PR'ı inceler ve onaylar**, sonra "Squash and merge"
7. Gün sonu: issue'ya 1–2 cümle not düş (ne bitti, nerede takıldın)

`main`'e doğrudan push yok. Her değişiklik PR ile gelir; böylece ikimiz de her satırı görmüş oluruz
(sunumda hoca herkese her kısmı sorabilir).

## PR incelerken bakılacaklar

- Testler yeşil mi (GitHub Actions ✓)?
- **Sızıntı var mı?** Test kümesi kullanılmış mı, sözlük/normalizasyon test verisinden mi öğrenilmiş?
- Kod anlaşılır mı? Anlamadığın satırı sor; açıklayamadığımız kod repoda kalmaz.

## Altın kurallar (hocanın şablonundan)

| Kural | Bizde nasıl |
|---|---|
| Test kümesi en sonda **bir kez** | `scripts/evaluate_test.py` kilitli, yalnızca config dondurulduktan sonra (O-04) |
| Sızıntı yok | Bölme eTLD+1'e göre; sözlük yalnızca eğitimden; `domain_overlap` = 0 |
| Seed sabit | `set_seed`, her ana model 3 tohum: 42, 123, 2026 |
| Model ekip tarafından yazılır | `models.py`, `train.py`, `distill.py` bizim kodumuz |
| YZ kullanımı beyan edilir | Her PR'da "Yapay zekâ kullanımı" bölümü dolduruluyor |

## Sonuçları kaydetme

- Eğitim çıktıları `runs/` altında (git'e girmez, büyük). Önemli koşuları Google Drive'daki
  ortak klasöre kopyalayın.
- Rapora girecek tablolar `results/tables/`, şekiller `results/figures/` altında **git'e girer**.
- Her tablo dosya adında deneyi ve config'i taşısın: `e2_T4_a0.5_val.csv`.

## Colab

`notebooks/colab_baslangic.ipynb` → Colab'da aç → Çalışma zamanı: T4 GPU. Defter repoyu klonlar,
veriyi indirir ve bölmeleri üretir. `runs/` klasörünü Drive'a bağlamak için defterdeki adımı kullanın,
yoksa oturum kapanınca kaybolur.
