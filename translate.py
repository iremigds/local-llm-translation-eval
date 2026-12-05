"""
translate.py
Ollama üzerinden yerel LLM ile EN -> TR çeviri yapan yardımcı fonksiyonlar.
Doğrudan çalıştırılırsa dev setinden 5 cümle ile duman testi yapar.
"""
import re
import time

import ollama
import pandas as pd

# ---- Sabit parametreler (raporda aynen yazılacak) ----
MODEL = "llama3.2:3b"
SEED = 42
NUM_CTX = 2048
NUM_PREDICT = 256   # max çıktı token sayısı: tekrar döngüsüne giren çıktıları keser
                    # (normal çevirilerin en uzunu ~113 token, yani sınır normal çıktıları etkilemez)

SYSTEM_PROMPT = (
    "You are a professional English-to-Turkish translator. "
    "Translate the user's English sentence into natural, fluent Turkish. "
    "Output ONLY the Turkish translation. "
    "Do not add explanations, notes, quotation marks, or the original text."
)


def build_messages(src: str) -> list[dict]:
    """Kaynak cümleden chat mesajlarını oluşturur."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"English: {src}\nTurkish:"},
    ]


PREFIX_RE = re.compile(r"^(turkish|türkçe|translation|çeviri)\s*:\s*", re.IGNORECASE)


def clean_output(text: str) -> str:
    """Model çıktısından gereksiz ekleri temizler."""
    text = text.strip()
    text = text.split("\n")[0].strip()          # sadece ilk satır (açıklama eklediyse at)
    text = PREFIX_RE.sub("", text)               # "Turkish:" gibi önekleri sil
    if len(text) >= 2 and text[0] in "\"“'" and text[-1] in "\"”'":
        text = text[1:-1].strip()                # baştaki/sondaki tırnakları sil
    return text


def translate(src: str, temperature: float, model: str = MODEL, seed: int = SEED) -> dict:
    """Tek cümleyi çevirir; ham çıktı, temiz çıktı, süre ve token sayılarını döndürür."""
    t0 = time.perf_counter()
    resp = ollama.chat(
        model=model,
        messages=build_messages(src),
        options={"temperature": temperature, "seed": seed,
                 "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
    )
    elapsed = time.perf_counter() - t0
    raw = resp.message.content
    return {
        "raw": raw,
        "hyp": clean_output(raw),
        "seconds": round(elapsed, 2),
        "prompt_tokens": resp.prompt_eval_count,
        "output_tokens": resp.eval_count,
    }


if __name__ == "__main__":
    dev = pd.read_csv("data/dev20.csv")
    for i, row in dev.head(5).iterrows():
        out = translate(row["src"], temperature=0.1)
        print(f"\n--- [{i}] {out['seconds']} sn | prompt_tok={out['prompt_tokens']} out_tok={out['output_tokens']}")
        print("SRC:", row["src"])
        print("HYP:", out["hyp"])
        print("REF:", row["ref"])
        if out["raw"].strip() != out["hyp"]:
            print("RAW:", repr(out["raw"]))   # temizlik bir şey değiştirdiyse göster