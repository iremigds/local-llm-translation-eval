"""
prepare_data.py
WMT18 EN-TR test setinden 100 cümlelik test seti ve 20 cümlelik dev seti seçer.
İki set birbiriyle çakışmaz. Seçim seed=42 ile tekrarlanabilir.
"""
import pandas as pd

SEED = 42
N_TEST = 100
N_DEV = 20
MIN_WORDS, MAX_WORDS = 5, 40   # çok kısa (başlık) ve çok uzun cümleleri ele

# 1) Ham dosyaları oku
with open("data/wmt18.en-tr.en", encoding="utf-8") as f:
    src = [line.strip() for line in f]
with open("data/wmt18.en-tr.tr", encoding="utf-8") as f:
    ref = [line.strip() for line in f]

assert len(src) == len(ref), "Kaynak ve referans satır sayıları farklı!"

# 2) DataFrame'e çevir; line_id = orijinal dosyadaki satır numarası
df = pd.DataFrame({"line_id": range(len(src)), "src": src, "ref": ref})
df["src_words"] = df["src"].str.split().str.len()

# 3) Uzunluk filtresi
filtered = df[
    (df["src_words"] >= MIN_WORDS)
    & (df["src_words"] <= MAX_WORDS)
    & (df["ref"] != "")
]

# 4) Tek seferde 120 örnek çek, ilk 100'ü test, kalan 20'si dev
sample = filtered.sample(n=N_TEST + N_DEV, random_state=SEED)
test = sample.iloc[:N_TEST].sort_values("line_id")
dev = sample.iloc[N_TEST:].sort_values("line_id")

assert set(test["line_id"]).isdisjoint(dev["line_id"]), "Test ve dev çakışıyor!"

# 5) Kaydet
cols = ["line_id", "src", "ref"]
test[cols].to_csv("data/test100.csv", index=False)
dev[cols].to_csv("data/dev20.csv", index=False)

# 6) Özet
print(f"Toplam çift          : {len(df)}")
print(f"Filtre sonrası       : {len(filtered)}  ({MIN_WORDS}-{MAX_WORDS} kelime)")
print(f"Test seti            : {len(test)}  -> data/test100.csv")
print(f"Dev seti             : {len(dev)}  -> data/dev20.csv")
print(f"Test ort. kelime (EN): {test['src'].str.split().str.len().mean():.1f}")
print(f"Test ort. kelime (TR): {test['ref'].str.split().str.len().mean():.1f}")
print("\nÖrnek test çifti:")
print("EN:", test.iloc[0]["src"])
print("TR:", test.iloc[0]["ref"])