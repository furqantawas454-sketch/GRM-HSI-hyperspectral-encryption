# Figures for the preliminaries: class spectra (each material has its own spectrum) and how much the bands repeat each other.
from common import *; from schemes import Villasenor, VKEY, to8
P, gt = load_scene("PaviaU"); B = P.shape[2]; X = P.reshape(-1, B).astype(float); y = gt.ravel()
names = ["Asphalt", "Meadows", "Gravel", "Trees", "Metal sheets", "Bare soil", "Bitumen", "Bricks", "Shadows"]
cols = ["#0072B2", "#E69F00", "#009E73", "#F0E442", "#56B4E9", "#D55E00", "#CC79A7", "#000000", "#999999"]
wl = np.linspace(430, 860, B)
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw={"width_ratios": [1.35, 1]})
for c in range(1, 10):
    m = X[y == c].mean(0); s = X[y == c].std(0); ax[0].plot(wl, m, color=cols[c-1], lw=1, label=names[c-1]); ax[0].fill_between(wl, m-s, m+s, color=cols[c-1], alpha=.08, lw=0)
ax[0].set_xlabel("wavelength (nm)"); ax[0].set_ylabel("value"); ax[0].legend(fontsize=6, ncol=1, frameon=False, loc="center left", bbox_to_anchor=(1.0, .5)); ax[0].set_title("(a) mean spectrum of each class, Pavia University", loc="left", fontsize=8, pad=2); ax[0].set_xlim(430, 860)
R = np.corrcoef(X[y > 0].T); Rm = np.ma.masked_where(np.triu(np.ones_like(R, bool), 1), R)
im = ax[1].pcolormesh(wl, wl, Rm, cmap="viridis", vmin=min(0, R.min()), vmax=1, shading="nearest", rasterized=True)
cs = ax[1].contour(wl, wl, np.where(np.triu(np.ones_like(R, bool), 1), np.nan, R), levels=[.5, .9], colors=["w", "k"], linewidths=[.7, .9], linestyles=["--", "-"])
ax[1].plot([430, 860], [430, 860], color="0.3", lw=.5); ax[1].set_xlim(430, 860); ax[1].set_ylim(860, 430); ax[1].set_aspect("equal")
for a_ in (ax[1].axvline, ax[1].axhline): a_(700, color="#D55E00", lw=.8, ls=":")
ax[1].text(470, 520, "visible", fontsize=7, ha="left", va="center", color="k"); ax[1].text(845, 820, "NIR", fontsize=7, ha="right", va="center", color="k")
ax[1].text(706, 440, "red edge\n(700 nm)", fontsize=6.5, color="#D55E00", ha="left", va="top")
ax[1].legend([plt.Line2D([], [], color="k", lw=.8), plt.Line2D([], [], color="0.5", lw=.6, ls="--")], [r"$r=0.9$", r"$r=0.5$"], loc="upper right", bbox_to_anchor=(1.0, .82), fontsize=6.5, frameon=False, handlelength=1.6)
ax[1].set_xlabel("wavelength (nm)"); ax[1].set_ylabel("wavelength (nm)"); ax[1].set_title("(b) correlation between bands", loc="left", fontsize=8, pad=2)
cb = plt.colorbar(im, ax=ax[1], fraction=.046, pad=.03); cb.set_label("correlation", fontsize=7); fig.tight_layout(w_pad=1.0); savefig(fig, "fig_spectra")
print("share of band pairs with correlation > 0.9:", (R[np.triu_indices(B, 1)] > .9).mean()); setnum(r09=(R[np.triu_indices(B, 1)] > .9).mean())
# one changed bit with Villasenor: how many cipher values change?
for nm in ("IndianPines", "PaviaU"):
    Q, _ = load_scene(nm); I = to8(Q); V = Villasenor(VKEY, Q.shape); C = V.enc(I); I2 = I.copy(); I2[10, 10, 10] ^= 1; d = 100*np.mean(C != V.enc(I2)); print(nm, "Villasenor NPCR after one bit", d); setnum(**{f"villa_npcr_{nm}": d})
