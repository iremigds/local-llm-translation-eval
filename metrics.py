"""
metrics.py
outputs/ altındaki her koşu için BLEU, chrF (sacrebleu) ve METEOR (NLTK) hesaplar.

Çıktılar:
  results/summary.csv             -> koşu başına corpus-level skorlar + hız
  results/sentence_scores.csv     -> cümle başına skorlar (uyuşmazlık analizi için)
  results/signatures.txt          -> sacrebleu signature'ları (raporda verilecek)

Notlar:
  - BLEU ve chrF corpus-level hesaplanır (n-gram istatistikleri tüm korpus üzerinden toplanır).
  - NLTK METEOR sadece cümle düzeyinde çalışır; corpus skoru = cümle skorlarının ortalaması.
  - NLTK METEOR İngilizce için tasarlanmıştır (WordNet eş anlamlıları + Porter stemmer);
    Türkçe'de pratikte yalnızca birebir kelime eşleşmesi çalışır.
"""
import glob
import os
import sys

import pandas as pd
from nltk import word_tokenize
from nltk.translate.meteor_score import meteor_score
from sacrebleu.metrics import BLEU, CHRF

corpus_bleu = BLEU()                        # varsayılan: tok=13a, smooth=exp
corpus_chrf = CHRF()                        # varsayılan: char order 6, beta 2
sent_bleu = BLEU(effective_order=True)      # cümle düzeyinde BLEU için gerekli
sent_chrf = CHRF()


def meteor(ref: str, hyp: str) -> float:
    if not hyp.strip():
        return 0.0
    return meteor_score([word_tokenize(ref)], word_tokenize(hyp))


def main():
    # Kullanım: python metrics.py [outputs_klasörü] [results_klasörü]
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs"
    res_dir = sys.argv[2] if len(sys.argv) > 2 else "results"
    os.makedirs(res_dir, exist_ok=True)
    summary, sentences, signatures = [], [], {}

    for path in sorted(glob.glob(f"{out_dir}/*.csv")):
        run = os.path.basename(path).replace(".csv", "")
        df = pd.read_csv(path)
        df["hyp"] = df["hyp"].fillna("").astype(str)
        hyps, refs = df["hyp"].tolist(), df["ref"].tolist()

        # ---- Corpus-level ----
        bleu = corpus_bleu.corpus_score(hyps, [refs])
        chrf = corpus_chrf.corpus_score(hyps, [refs])
        met = [meteor(r, h) for r, h in zip(refs, hyps)]

        size, temp, seed = run.split("_")          # "3b", "T0.1", "s42"
        summary.append({
            "run": run, "model": size, "temperature": float(temp[1:]), "seed": int(seed[1:]),
            "BLEU": round(bleu.score, 2),
            "chrF": round(chrf.score, 2),
            "METEOR": round(100 * sum(met) / len(met), 2),   # 0-100 ölçeğine çevrildi
            "sec_per_sent": round(df["seconds"].mean(), 2),
            "out_tokens_per_sent": round(df["output_tokens"].mean(), 1),
        })
        signatures["BLEU"] = str(corpus_bleu.get_signature())
        signatures["chrF"] = str(corpus_chrf.get_signature())

        # ---- Sentence-level ----
        for (_, r), m in zip(df.iterrows(), met):
            sentences.append({
                "run": run, "line_id": r["line_id"],
                "BLEU": round(sent_bleu.sentence_score(r["hyp"], [r["ref"]]).score, 2),
                "chrF": round(sent_chrf.sentence_score(r["hyp"], [r["ref"]]).score, 2),
                "METEOR": round(100 * m, 2),
                "src": r["src"], "hyp": r["hyp"], "ref": r["ref"],
            })

    summary_df = pd.DataFrame(summary).sort_values(["model", "temperature", "seed"])
    summary_df.to_csv(f"{res_dir}/summary.csv", index=False)
    pd.DataFrame(sentences).to_csv(f"{res_dir}/sentence_scores.csv", index=False)
    with open(f"{res_dir}/signatures.txt", "w") as f:
        for k, v in signatures.items():
            f.write(f"{k}: {v}\n")

    print(summary_df.to_string(index=False))
    print("\nsacrebleu signatures:")
    for k, v in signatures.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
