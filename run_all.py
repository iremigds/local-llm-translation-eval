"""
run_all.py
Test setindeki 100 cümleyi tüm deney ayarlarıyla çevirir ve outputs/ klasörüne kaydeder.

Koşular:
  - llama3.2:3b @ T=0.1, 0.7, 1.2 (seed=42)      -> ana temperature deneyi
  - llama3.2:3b @ T=1.2, seed=43 ve 44           -> yüksek T'de varyans (C2)
  - llama3.2:1b @ T=0.1 (seed=42)                -> model boyutu karşılaştırması (G1)

Bir koşunun çıktı dosyası zaten varsa atlanır (yarıda kalırsa kaldığı yerden devam eder).
"""
import json
import os

import pandas as pd
from tqdm import tqdm

from translate import NUM_CTX, NUM_PREDICT, SYSTEM_PROMPT, translate

RUNS = [
    # (model,          temperature, seed)
    ("llama3.2:3b", 0.1, 42),
    ("llama3.2:3b", 0.7, 42),
    ("llama3.2:3b", 1.2, 42),
    ("llama3.2:3b", 1.2, 43),
    ("llama3.2:3b", 1.2, 44),
    ("llama3.2:1b", 0.1, 42),
]


def run_name(model: str, temperature: float, seed: int) -> str:
    size = model.split(":")[1]                     # "3b" / "1b"
    return f"{size}_T{temperature}_s{seed}"


def main():
    os.makedirs("outputs", exist_ok=True)
    test = pd.read_csv("data/test100.csv")

    # Deney ayarlarını kaydet (rapor ve tekrarlanabilirlik için)
    with open("outputs/run_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {"runs": RUNS, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "system_prompt": SYSTEM_PROMPT,
             "n_sentences": len(test)},
            f, ensure_ascii=False, indent=2,
        )

    warmed_up = set()
    for model, temperature, seed in RUNS:
        name = run_name(model, temperature, seed)
        path = f"outputs/{name}.csv"
        if os.path.exists(path):
            print(f"[atla] {path} zaten var")
            continue

        # Warm-up: modeli RAM'e yükle, bu çağrının süresi ölçüme girmesin
        if model not in warmed_up:
            print(f"[warm-up] {model} yükleniyor...")
            translate("Hello.", temperature=0.1, model=model, seed=seed)
            warmed_up.add(model)

        rows = []
        for _, r in tqdm(test.iterrows(), total=len(test), desc=name):
            out = translate(r["src"], temperature=temperature, model=model, seed=seed)
            rows.append({
                "line_id": r["line_id"], "src": r["src"], "ref": r["ref"],
                "hyp": out["hyp"], "raw": out["raw"], "seconds": out["seconds"],
                "prompt_tokens": out["prompt_tokens"], "output_tokens": out["output_tokens"],
            })

        df = pd.DataFrame(rows)
        df.to_csv(path, index=False)
        print(f"[kaydedildi] {path} | ort. süre {df['seconds'].mean():.2f} sn/cümle")

    print("\nTüm koşular tamamlandı.")


if __name__ == "__main__":
    main()
