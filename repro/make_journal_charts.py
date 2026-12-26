# -*- coding: utf-8 -*-
"""Графики для журнальной статьи МИСиС: рис. 1 — время объяснения (лог-шкала),
рис. 2 — стабильность объяснений в зависимости от уровня шума.
Данные читаются из journal_results.json (результат реального прогона)."""
import json

import matplotlib.font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

with open('/home/z/my-project/scripts/journal_results.json', encoding='utf-8') as f:
    res = json.load(f)

methods = ["LIME", "SHAP", "FDT"]
colors = ["#4C72B0", "#DD8452", "#55A868"]
times = [res[m]["time_ms"] for m in methods]
noise_keys = ["5%", "10%", "15%", "20%"]
stability = {m: [res[m]["stability_by_noise"][k] for k in noise_keys] for m in methods}

# --- Рис. 1: время одного объяснения ---
fig, ax = plt.subplots(figsize=(4.8, 3.4), constrained_layout=True)
bars = ax.bar(methods, times, color=colors, width=0.55)
ax.set_yscale("log")
ax.set_ylim(1e-3, 300)
for bar, v in zip(bars, times):
    label = f"{v:.2f} мс" if v < 1 else f"{v:.1f} мс"
    ax.text(bar.get_x() + bar.get_width() / 2, v * 1.35, label,
            ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylabel("Время одного объяснения, мс (лог-шкала)", fontsize=10)
ax.set_xlabel("Метод", fontsize=10)
ax.tick_params(labelsize=10)
ax.grid(axis="y", which="major", alpha=0.3)
fig.savefig("/home/z/my-project/latex_build/graph_time.png", dpi=300)
print("graph_time.png: ", [round(t, 3) for t in times], "мс")

# --- Рис. 2: стабильность от уровня шума ---
fig, ax = plt.subplots(figsize=(4.8, 3.4), constrained_layout=True)
markers = ["o", "s", "^"]
x = [5, 10, 15, 20]
for m, c, mk in zip(methods, colors, markers):
    ax.plot(x, stability[m], color=c, marker=mk, markersize=6, linewidth=1.8, label=m)
    for xi, yi in zip(x, stability[m]):
        ax.annotate(f"{yi:.2f}", (xi, yi),
                    textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=8)
ax.set_ylim(0.45, 1.06)
ax.set_xticks(x)
ax.set_xlabel("Относительный шум на входе, %", fontsize=10)
ax.set_ylabel("Индекс Жаккара (топ-3 признака)", fontsize=10)
ax.tick_params(labelsize=10)
ax.grid(alpha=0.3)
ax.legend(fontsize=10, loc="lower left", framealpha=0.9)
fig.savefig("/home/z/my-project/latex_build/graph_stability.png", dpi=300)
print("graph_stability.png: ", {m: stability[m] for m in methods})
