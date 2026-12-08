from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

results_dir = Path("results")
results_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

n_samples, n_rna, n_prot = 150, 60, 50
latent = rng.normal(0.0, 1.0, size=n_samples)
rna = rng.normal(0.0, 1.0, size=(n_samples, n_rna)) + np.outer(latent, np.r_[np.full(8, 0.7), np.zeros(n_rna - 8)])
prot = rng.normal(0.0, 1.0, size=(n_samples, n_prot)) + np.outer(latent, np.r_[np.full(8, 0.65), np.zeros(n_prot - 8)])

rna_na = rng.random(rna.shape) < 0.03
prot_na = rng.random(prot.shape) < 0.04
rna[rna_na] = np.nan
prot[prot_na] = np.nan

rna_imp = np.where(np.isnan(rna), np.nanmedian(rna, axis=0), rna)
prot_imp = np.where(np.isnan(prot), np.nanmedian(prot, axis=0), prot)

corr_sub = np.corrcoef(rna_imp[:, :15].T, prot_imp[:, :15].T)[:15, 15:]
pairs = [
{
"rna_feature": f"RNA_{i + 1:03d}",
"prot_feature": f"PROT_{j + 1:03d}",
"pearson_r": round(float(corr_sub[i, j]), 4),
"abs_r": round(float(abs(corr_sub[i, j])), 4),
}
for i in range(15)
for j in range(15)
]

pd.DataFrame(pairs).sort_values("abs_r", ascending=False).head(25).to_csv(
results_dir / "top25_cross_layer_correlations.csv", index=False
)
pd.DataFrame([
{"layer": "RNA", "n_samples": n_samples, "n_features": n_rna, "missing_pct": round(float(rna_na.mean() * 100), 2)},
{"layer": "PROT", "n_samples": n_samples, "n_features": n_prot, "missing_pct": round(float(prot_na.mean() * 100), 2)},
]).to_csv(results_dir / "multi_omics_qc_summary.csv", index=False)

fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=300)
im = ax.imshow(corr_sub, cmap="coolwarm", vmin=-0.8, vmax=0.8, aspect="auto")
fig.colorbar(im, ax=ax, label="Pearson r")
ax.set_title("Cross-Omics Correlation Matrix (First 15 RNA vs. PROT)")
ax.set_xlabel("PROT Feature Index (0..14)")
ax.set_ylabel("RNA Feature Index (0..14)")
fig.tight_layout()
fig.savefig(results_dir / "cross_layer_correlation_matrix.png")
plt.close(fig)
