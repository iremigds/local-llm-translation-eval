"""
live_demo.py — Video için canlı testler (kesintisiz çalıştırılacak).

Kullanım:
  python live_demo.py           # tüm bölümler
  python live_demo.py 1         # sadece bölüm 1
  python live_demo.py 2 3       # bölüm 2 ve 3

Bölümler:
  1) Aynı 5 cümle, iki temperature (0.1 ve 1.2), metrikler canlı hesaplanır
  2) Metriklerin yargımla uyuşmadığı örnek (line_id 2313)
  3) Veri setinde olmayan 3 yeni cümle (deyim + teknik terim dahil)
  4) (Defense / B1 deneyi) Anlamı aynı, yüzeyi farklı çevirilerin BLEU/chrF skorları
"""
import sys

import pandas as pd

from metrics import corpus_bleu, corpus_chrf, meteor, sent_bleu, sent_chrf
from translate import MODEL, SEED, translate

TEMPS = (0.1, 1.2)
DEMO_IDS = [2442, 1855, 1650, 2313, 466]      # test setinden 5 cümle
DISAGREE_ID = 2313

NEW_SENTENCES = [
    # (kaynak, benim yazdığım referans çeviri)
    ("I will call you when I arrive at the station.",
     "İstasyona vardığımda seni arayacağım."),
    ("It's raining cats and dogs, so the match was postponed.",          # deyim
     "Bardaktan boşanırcasına yağmur yağıyor, bu yüzden maç ertelendi."),
    ("The model minimizes the cross-entropy loss with gradient descent.",  # teknik terim
     "Model, çapraz entropi kaybını gradyan inişi ile en aza indirir."),
]


def scores(hyp: str, ref: str) -> str:
    b = sent_bleu.sentence_score(hyp, [ref]).score
    c = sent_chrf.sentence_score(hyp, [ref]).score
    m = 100 * meteor(ref, hyp)
    return f"BLEU={b:5.1f}  chrF={c:5.1f}  METEOR={m:5.1f}"


def header(title: str):
    print("\n" + "=" * 90 + f"\n{title}\n" + "=" * 90)


def part1(test):
    header(f"BÖLÜM 1 — Aynı 5 cümle, T={TEMPS[0]} ve T={TEMPS[1]} ({MODEL}, seed={SEED})")
    rows = test.set_index("line_id").loc[DEMO_IDS].reset_index()
    for t in TEMPS:
        print(f"\n--- Temperature = {t} ---")
        hyps = []
        for _, r in rows.iterrows():
            out = translate(r["src"], temperature=t)
            hyps.append(out["hyp"])
            print(f"\n[{r['line_id']}] SRC: {r['src']}")
            print(f"       HYP: {out['hyp']}")
            print(f"       REF: {r['ref']}")
            print(f"       {scores(out['hyp'], r['ref'])}   ({out['seconds']} sn)")
        refs = rows["ref"].tolist()
        b = corpus_bleu.corpus_score(hyps, [refs]).score
        c = corpus_chrf.corpus_score(hyps, [refs]).score
        m = 100 * sum(meteor(r, h) for r, h in zip(refs, hyps)) / len(hyps)
        print(f"\n>>> 5 cümlelik corpus skorları @ T={t}: BLEU={b:.1f}  chrF={c:.1f}  METEOR={m:.1f}")


def part2(test):
    header(f"BÖLÜM 2 — Metriklerin yargımla uyuşmadığı örnek (line_id {DISAGREE_ID})")
    r = test.set_index("line_id").loc[DISAGREE_ID]
    out = translate(r["src"], temperature=0.1)
    print(f"SRC: {r['src']}\nHYP: {out['hyp']}\nREF: {r['ref']}\n{scores(out['hyp'], r['ref'])}")
    good = test.set_index("line_id").loc[466]
    good_hyp = ("Olay, dünyanın dört bir yanındaki yüksek binaların dışlarındaki malzeme "
                "güvenliği konusunda soruların canlanmasına neden olabilir.")
    print(f"\nKarşılaştırma — doğru bir çeviri (line_id 466):\nHYP: {good_hyp}\nREF: {good['ref']}")
    print(scores(good_hyp, good["ref"]))


def part3():
    header("BÖLÜM 3 — Veri setinde olmayan 3 yeni cümle")
    for src, ref in NEW_SENTENCES:
        out = translate(src, temperature=0.1)
        print(f"\nSRC: {src}\nHYP: {out['hyp']}\nREF: {ref}   (kendi çevirim)\n{scores(out['hyp'], ref)}")


def part4():
    header("BÖLÜM 4 — (B1 deneyi) Aynı anlam, farklı yüzey")
    ref = "Uber yakın zamanda müşteri olarak kayıt oldu."
    variants = [
        "Uber son zamanlarda bir müşteri olarak kaydoldu.",   # modelin çevirisi
        "Uber son zamanlarda müşteri olarak kayıt oldu.",     # sadece eş anlamlı farkı
        "Uber yakın zamanda müşteri olarak kaydoldu.",        # sadece ünlü düşmesi / bitişik yazım
        ref,                                                  # referansın kendisi
    ]
    print(f"REF: {ref}")
    for h in variants:
        print(f"  {scores(h, ref)}  | {h}")


if __name__ == "__main__":
    parts = [int(a) for a in sys.argv[1:]] or [1, 2, 3, 4]
    test = pd.read_csv("data/test100.csv")
    print(f"Model: {MODEL} | seed: {SEED}")
    translate("Hello.", temperature=0.1)     # warm-up (modeli belleğe yükle)
    if 1 in parts: part1(test)
    if 2 in parts: part2(test)
    if 3 in parts: part3()
    if 4 in parts: part4()
