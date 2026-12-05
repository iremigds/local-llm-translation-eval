"""
plot.py
Temperature'ın BLEU, chrF ve METEOR üzerindeki etkisini çizer (llama3.2:3b).
T=1.2'de 3 seed (42, 43, 44) koşulduğu için nokta = ortalama, hata çubuğu = min-max aralığı.

Çıktılar:
  results/temperature_plot.png
  results/temperature_table.csv
"""
import matplotlib.pyplot as plt
import pandas as pd

METRICS = ["BLEU", "chrF", "METEOR"]
COLORS = {"BLEU": "#257de0", "chrF": "#f47230", "METEOR": "#00b894"}   # sabit kategorik sıra
MARKERS = {"BLEU": "o", "chrF": "s", "METEOR": "^"}                     # renk + şekil (renk körlüğü)

df = pd.read_csv("results/summary.csv")
df = df[df["model"] == "3b"]

# Her temperature için ortalama, min, max (T=0.1 ve 0.7'de tek seed -> min=max=ortalama)
agg = df.groupby("temperature")[METRICS].agg(["mean", "min", "max"])
agg.round(2).to_csv("results/temperature_table.csv")

fig, ax = plt.subplots(figsize=(7, 4.5), dpi=200)
temps = agg.index.values

for m in METRICS:
    mean, lo, hi = agg[(m, "mean")], agg[(m, "min")], agg[(m, "max")]
    ax.errorbar(
        temps, mean, yerr=[mean - lo, hi - mean],
        color=COLORS[m], marker=MARKERS[m], markersize=8, linewidth=2,
        capsize=4, elinewidth=1.5, label=m,
    )
    # Doğrudan etiketler: her noktanın değeri
    for t, v in zip(temps, mean):
        ax.annotate(f"{v:.1f}", (t, v), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8, color="#333333")

ax.set_xticks(temps)
ax.set_xlabel("Temperature")
ax.set_ylabel("Score (0-100)")
ax.set_ylim(0, 50)
ax.set_title("llama3.2:3b (Q4_K_M), EN→TR, WMT18 (n=100)\n"
             "T=1.2: mean of 3 seeds, bars = min–max", fontsize=10)
ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper right", ncol=3)

fig.tight_layout()
fig.savefig("results/temperature_plot.png")
print(agg.round(2).to_string())
print("\nKaydedildi: results/temperature_plot.png, results/temperature_table.csv")
