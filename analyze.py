"""
analyze.py
Ana koşu (llama3.2:3b, T=0.1) üzerinde metrik uyuşmazlığı adaylarını ve
ekleme/atlama (hallucination/omission) adaylarını listeler.
Bu liste insan değerlendirmesi için ADAY listesidir: son kararı siz verirsiniz.

Çıktılar:
  results/candidates_bleu_vs_chrf.csv   -> chrF yüksek, BLEU düşük (A4, B1)
  results/candidates_untranslated.csv   -> İngilizce kelime kalmış ama skorlar orta/yüksek
  results/candidates_length.csv         -> çıktı/referans uzunluk oranı uç değerler (D1, D2)
  results/seed_variation.txt            -> aynı seed / farklı seed tekrar edilebilirliği (C2)
"""
import re

import pandas as pd

MAIN_RUN = "3b_T0.1_s42"
s = pd.read_csv("results/sentence_scores.csv")
main = s[s["run"] == MAIN_RUN].copy()
main["hyp"] = main["hyp"].fillna("")

# 1) BLEU ve chrF ayrışması: chrF - BLEU farkı en büyük olanlar
main["chrf_minus_bleu"] = main["chrF"] - main["BLEU"]
cols = ["line_id", "BLEU", "chrF", "METEOR", "src", "hyp", "ref"]
main.sort_values("chrf_minus_bleu", ascending=False)[cols + ["chrf_minus_bleu"]].head(15) \
    .to_csv("results/candidates_bleu_vs_chrf.csv", index=False)

# 2) Çevrilmemiş İngilizce kelimeler (basit sezgisel yöntem: yaygın İngilizce kelimeler)
EN_WORDS = r"\b(the|and|of|to|is|are|was|for|with|that|this|have|has|which|from|by|on|in)\b"
main["en_word_count"] = main["hyp"].str.lower().str.count(EN_WORDS)
main[main["en_word_count"] > 0].sort_values("chrF", ascending=False)[cols + ["en_word_count"]] \
    .to_csv("results/candidates_untranslated.csv", index=False)

# 3) Uzunluk oranı (karakter): çok kısa -> atlama, çok uzun -> ekleme/tekrar
main["len_ratio"] = (main["hyp"].str.len() / main["ref"].str.len()).round(2)
pd.concat([main.nsmallest(5, "len_ratio"), main.nlargest(5, "len_ratio")])[cols + ["len_ratio"]] \
    .to_csv("results/candidates_length.csv", index=False)

# 4) Seed tekrar edilebilirliği (C2)
out = lambda n: pd.read_csv(f"outputs/{n}.csv")["hyp"].fillna("")
h42, h43, h44 = out("3b_T1.2_s42"), out("3b_T1.2_s43"), out("3b_T1.2_s44")
t01, t07 = out("3b_T0.1_s42"), out("3b_T0.7_s42")
lines = [
    f"T=1.2, seed 42 vs 43 aynı çeviri : {(h42 == h43).sum()}/100",
    f"T=1.2, üç seed de aynı           : {((h42 == h43) & (h43 == h44)).sum()}/100",
    f"T=0.1 vs T=0.7 (seed 42) aynı    : {(t01 == t07).sum()}/100",
]
# 5) Aynı ayarla iki ayrı çalıştırma (outputs_nocap vs outputs) ne kadar aynı?
#    num_predict sınırına takılan (256 token) cümleler hariç tutulur.
import os
if os.path.isdir("outputs_nocap"):
    lines.append("")
    lines.append("Aynı model+T+seed ile iki ayrı çalıştırma (256 token'a takılanlar hariç):")
    for run in ["3b_T0.1_s42", "3b_T0.7_s42", "3b_T1.2_s42", "3b_T1.2_s43", "3b_T1.2_s44", "1b_T0.1_s42"]:
        a, b = pd.read_csv(f"outputs_nocap/{run}.csv"), pd.read_csv(f"outputs/{run}.csv")
        keep = b["output_tokens"] < 256
        same = (a["hyp"].fillna("") == b["hyp"].fillna(""))[keep]
        lines.append(f"  {run:<13}: {same.sum()}/{keep.sum()} aynı")

with open("results/seed_variation.txt", "w") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))
print(f"\nChrF-BLEU farkı en büyük 5 cümle ({MAIN_RUN}):")
for _, r in main.sort_values("chrf_minus_bleu", ascending=False).head(5).iterrows():
    print(f"  [{r.line_id}] BLEU={r.BLEU:.1f} chrF={r.chrF:.1f} METEOR={r.METEOR:.1f}")
    print(f"     HYP: {r.hyp}\n     REF: {r.ref}")
print(f"\nİngilizce kelime kalan cümle sayısı: {(main['en_word_count'] > 0).sum()}/100")
print("Aday dosyaları results/ klasörüne yazıldı.")
