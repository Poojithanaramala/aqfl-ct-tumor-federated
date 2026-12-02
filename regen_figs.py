import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/kaggle/working/out3"
res = json.load(open(D + "/results.json")); S = len(res); g = lambda k: [r[k] for r in res]
plt.rcParams.update({"font.size": 8})
names = ["ResNet18\n(fine-tuned)", "Hybrid\ncentral", "H1", "H2", "H3", "H4", "H5", "H6", "FedAvg", "FedAvg\n(acc-wtd)"]
vals = [g("cnn"), g("central")] + [[r["local"][i] for r in res] for i in range(6)] + [g("plain"), g("weighted")]
mu = [np.mean(v) * 100 for v in vals]; sd = [np.std(v) * 100 for v in vals]
plt.figure(figsize=(6, 2.8))
plt.bar(range(10), mu, yerr=sd, capsize=2, color=["gray"] * 2 + ["tab:blue"] * 6 + ["tab:orange", "tab:green"])
plt.xticks(range(10), names, fontsize=6); plt.axhline(50, ls=":", c="k", lw=0.8); plt.ylim(0, 100)
plt.ylabel("Test accuracy (%)"); plt.tight_layout(); plt.savefig(D + "/fig_accuracy.pdf"); plt.close()
plt.figure(figsize=(6, 2.8)); x = np.arange(1, len(res[0]["curve_plain"]) + 1)
for key, lab in (("curve_plain", "FedAvg"), ("curve_weighted", "FedAvg (accuracy-weighted)")):
    C = np.array([r[key] for r in res]) * 100
    plt.plot(x, C.mean(0), marker="o", ms=3, label=lab)
    plt.fill_between(x, C.mean(0) - C.std(0), C.mean(0) + C.std(0), alpha=0.2)
plt.axhline(np.mean(g("central")) * 100, ls="--", c="gray", label="Hybrid, centralized")
plt.xlabel("Federated round"); plt.ylabel("Global test accuracy (%)"); plt.legend(fontsize=6)
plt.tight_layout(); plt.savefig(D + "/fig_rounds.pdf"); plt.close()
plt.figure(figsize=(3.4, 3.2))
for i, r in enumerate(res):
    plt.plot(*r["roc"], lw=1, label=f"seed {i}: AUC = {r['auc']:.3f}")
plt.plot([0, 1], [0, 1], "k--", lw=0.8); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.legend(loc="lower right", fontsize=6); plt.tight_layout(); plt.savefig(D + "/fig_roc.pdf"); plt.close()
print("done", S, "seeds")
