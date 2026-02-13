# src/plot_probe_matched.py
import json
import os
import matplotlib.pyplot as plt

PROBE_JSON = os.environ.get("PROBE_JSON", "runs/probe_matched_20251220_234702.json")

with open(PROBE_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

layers = data["layers"]
xs = [r["layer"] for r in layers]
acc = [r["groupkfold_by_question"]["acc"] for r in layers]
auc = [r["groupkfold_by_question"]["auc"] for r in layers]

best_layer = int(data["best_layer_by_question_acc"])
best_acc = float(data["best_layer_metrics"]["groupkfold_by_question"]["acc"])

plt.figure(figsize=(8, 4.8))
plt.plot(xs, acc, marker="o", linewidth=2, label="Accuracy (GroupKFold by question_id)")
plt.plot(xs, auc, marker="o", linewidth=2, label="ROC-AUC (GroupKFold by question_id)")
plt.axhline(0.5, linestyle="--", linewidth=1, label="Chance (0.5)")
plt.scatter([best_layer], [best_acc], s=80, zorder=5, label=f"Best layer = {best_layer}")

plt.xlabel("Layer")
plt.ylabel("Score")
plt.ylim(0.45, 1.02)
plt.title("Matched-question probe performance vs layer\n(label: ctx_expert vs ctx_novice; GroupKFold by question_id)")
plt.legend(loc="lower left", frameon=True)
plt.tight_layout()

out_path = os.environ.get("OUT_PATH", "runs/fig_probe_matched_perf_vs_layer.png")
plt.savefig(out_path, dpi=200)
print("saved:", out_path)
