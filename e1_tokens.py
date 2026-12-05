"""
e1_tokens.py — Defense E1: Türkçe cümleler neden daha fazla token tutar?

Test setindeki 100 çift için llama3.2:3b'nin KENDİ tokenizer'ı ile token sayar:
  - İngilizce kaynak cümle
  - Türkçe referans cümle (aynı anlam)
Ollama'nın `raw=True` modu sohbet şablonunu (system/user etiketleri) eklemez,
böylece prompt_eval_count yalnızca metnin token sayısını (+ BOS) verir.

Çıktı: results/token_stats.txt
"""
import ollama
import pandas as pd

MODEL = "llama3.2:3b"


def n_tokens(text: str) -> int:
    r = ollama.generate(model=MODEL, prompt=text, raw=True,
                        options={"num_predict": 1, "temperature": 0, "seed": 42})
    return r.prompt_eval_count


test = pd.read_csv("data/test100.csv")

# Önbellek kontrolü: Ollama ortak öneki önbellekten okursa sayı düşebilir
first, second = n_tokens("Hello world, this is a test."), n_tokens("Hello world, this is a test.")
offset = n_tokens("a")          # tek harf = 1 token + BOS -> BOS payını bulmak için
print(f"Önbellek kontrolü: aynı metin 1. ölçüm={first}, 2. ölçüm={second} | 'a' -> {offset}")

rows = []
for _, r in test.iterrows():
    rows.append({
        "line_id": r["line_id"],
        "en_tok": n_tokens(r["src"]), "tr_tok": n_tokens(r["ref"]),
        "en_words": len(r["src"].split()), "tr_words": len(r["ref"].split()),
        "en_chars": len(r["src"]), "tr_chars": len(r["ref"]),
    })
df = pd.DataFrame(rows)
df.to_csv("results/token_counts.csv", index=False)

# Hız: ana koşunun çıktı token sayısı ve süresi
run = pd.read_csv("outputs/3b_T0.1_s42.csv")
run = run[run["output_tokens"] < 256]                      # döngüye girenleri dışarıda bırak
tok_per_sec = run["output_tokens"].sum() / run["seconds"].sum()

lines = [
    f"Model tokenizer: {MODEL} (n={len(df)} cümle çifti, WMT18 test100)",
    "",
    f"{'':22}{'English (src)':>15}{'Turkish (ref)':>15}",
    f"{'Ort. kelime':22}{df.en_words.mean():>15.1f}{df.tr_words.mean():>15.1f}",
    f"{'Ort. karakter':22}{df.en_chars.mean():>15.1f}{df.tr_chars.mean():>15.1f}",
    f"{'Ort. token':22}{df.en_tok.mean():>15.1f}{df.tr_tok.mean():>15.1f}",
    f"{'Token / kelime':22}{df.en_tok.sum()/df.en_words.sum():>15.2f}{df.tr_tok.sum()/df.tr_words.sum():>15.2f}",
    f"{'Karakter / token':22}{df.en_chars.sum()/df.en_tok.sum():>15.2f}{df.tr_chars.sum()/df.tr_tok.sum():>15.2f}",
    "",
    f"TR / EN token oranı (aynı anlam): {df.tr_tok.sum()/df.en_tok.sum():.2f}x",
    f"TR token sayısı EN'den fazla olan cümle: {(df.tr_tok > df.en_tok).sum()}/{len(df)}",
    "",
    f"Üretim hızı (3b, T=0.1, döngüsüz cümleler): {tok_per_sec:.1f} token/sn",
    f"Ort. TR çıktı token sayısı: {run['output_tokens'].mean():.1f} -> ~{run['output_tokens'].mean()/tok_per_sec:.2f} sn/cümle",
]
with open("results/token_stats.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
