"""
a1_check.py — Defense A1 deneyi: prompt'tan bir satır silinince ne değişiyor?

Dev setinin (dev20) tamamını T=0.1 ile çevirir ve şunları raporlar:
  - modelin ham çıktısında açıklama / ek satır / önek olan cümle sayısı
  - temizlik (clean_output) sonrası corpus BLEU / chrF
Test setine dokunulmaz (prompt denemeleri dev setinde yapılır -> F4).

Kullanım:
  1) python a1_check.py                       -> orijinal prompt ile
  2) translate.py'de satırı yorum satırı yap  -> python a1_check.py
  3) Satırı geri aç!
"""
import pandas as pd

from metrics import corpus_bleu, corpus_chrf
from translate import build_messages, translate

dev = pd.read_csv("data/dev20.csv")
print("Modele giden mesajlar (ilk cümle için):")
for m in build_messages(dev.iloc[0]["src"]):
    print(f"  {m['role']:>6}: {m['content'][:110]!r}")

translate("Hello.", temperature=0.1)  # warm-up
raws, hyps, changed = [], [], 0
for _, r in dev.iterrows():
    out = translate(r["src"], temperature=0.1)
    raws.append(out["raw"]); hyps.append(out["hyp"])
    if out["raw"].strip() != out["hyp"]:
        changed += 1
        print(f"\n[{r['line_id']}] RAW: {out['raw'][:200]!r}\n         HYP: {out['hyp']}")

refs = dev["ref"].tolist()
print("\n" + "-" * 70)
print(f"Ham çıktısı temizlenmek zorunda kalan cümle : {changed}/{len(dev)}")
print(f"Çok satırlı ham çıktı                       : {sum(chr(10) in x.strip() for x in raws)}/{len(dev)}")
print(f"BLEU  (temiz çıktı) : {corpus_bleu.corpus_score(hyps, [refs]).score:.2f}")
print(f"chrF  (temiz çıktı) : {corpus_chrf.corpus_score(hyps, [refs]).score:.2f}")
print(f"BLEU  (ham çıktı)   : {corpus_bleu.corpus_score([x.strip() for x in raws], [refs]).score:.2f}")
