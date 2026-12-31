# Statistics of plain and encrypted cubes: false-colour views, histograms, 16-bit entropy, chi-square per band, correlations.
from common import *; from cipher import encrypt
RGB = {"IndianPines": (50, 27, 17), "PaviaU": (60, 30, 10), "Salinas": (50, 27, 17), "PaviaC": (60, 30, 10)}
def fc(c, bands):
    x = c[:, :, list(bands)].astype(float); lo, hi = np.percentile(x, (1, 99), axis=(0, 1)); return np.clip((x-lo)/(hi-lo), 0, 1)
def ent16(x):
    h = np.bincount(x.ravel(), minlength=65536); p = h[h > 0]/x.size; return float(-(p*np.log2(p)).sum())
def corr(a, b): return float(np.corrcoef(a.ravel().astype(float), b.ravel().astype(float))[0, 1])
def corrs(c):
    c = c.astype(float); s = c.shape[2]; idx = np.linspace(0, s-1, 10).astype(int)
    H = np.mean([corr(c[:, :-1, b], c[:, 1:, b]) for b in idx]); V = np.mean([corr(c[:-1, :, b], c[1:, :, b]) for b in idx])
    D = np.mean([corr(c[:-1, :-1, b], c[1:, 1:, b]) for b in idx]); S = np.mean([corr(c[:, :, b], c[:, :, b+1]) for b in idx[:-1]])
    return H, V, D, S
CRIT = 65535 + 1.6449*np.sqrt(2*65535)                      # chi-square critical value, 65535 degrees of freedom, 5%
rows_e, rows_c = [], []; views = {}
for nm in SCENES:
    P, gt = load_scene(nm); C = encrypt(P, KEY, NONCE); views[nm] = (P, C)
    R = np.random.default_rng(1).integers(0, 65536, P.shape, dtype=np.uint16)
    eP, eC, eR = ent16(P), ent16(C), ent16(R)
    chi = np.array([((np.bincount(C[:, :, b].ravel(), minlength=65536) - C[:, :, b].size/65536)**2/(C[:, :, b].size/65536)).sum() for b in range(P.shape[2])])
    # for small bands chi-square with 65536 bins is weak; use the high byte (256 bins) as well
    chi8 = np.array([((np.bincount((C[:, :, b] >> 8).ravel(), minlength=256) - C[:, :, b].size/256)**2/(C[:, :, b].size/256)).sum() for b in range(P.shape[2])])
    rows_e.append([nm, f"{P.shape[0]}$\\times${P.shape[1]}$\\times${P.shape[2]}", f"{eP:.4f}", f"{eC:.4f}", f"{eR:.4f}", f"{(chi < CRIT).mean()*100:.1f}", f"{(chi8 < 293.25).mean()*100:.1f}"])
    cp, cc = corrs(P), corrs(C); rows_c += [[nm, "plain"] + [fmt(v) for v in cp], ["", "encrypted"] + [fmt(v) for v in cc]]
    print(nm, eP, eC, eR, (chi < CRIT).mean(), (chi8 < 293.25).mean(), cp, cc)
    setnum(**{f"ent_{nm}": eC, f"entR_{nm}": eR, f"chi_{nm}": (chi < CRIT).mean(), f"chi8_{nm}": (chi8 < 293.25).mean(), f"cS_{nm}": cc[3], f"pS_{nm}": cp[3]})
write_table("t_entropy", "Entropy and chi-square tests of the encrypted cubes.", "tab:entropy",
            ["Scene", "Size", "$H$ plain", "$H$ encrypted", "$H$ random", r"$\chi^2$ pass, 16 bit (\%)", r"$\chi^2$ pass, high byte (\%)"], rows_e, "llrrrrr",
            "$H$ is the 16-bit Shannon entropy of the whole cube (ideal 16). ``Random'' is a cube of uniform random 16-bit numbers of the same size, so it shows the value that the sample size allows. Chi-square is applied to every band at the 5\\% level.")
write_table("t_corr", "Correlation of neighbouring values in the plain and encrypted cubes.", "tab:corr",
            ["Scene", "Cube", "Horizontal", "Vertical", "Diagonal", "Spectral"], rows_c, "llrrrr",
            "Spatial values are means over 10 bands spread over the spectrum; ``spectral'' is the correlation between neighbouring bands at the same pixel.")
wr = [views[n][0].shape[1]/views[n][0].shape[0] for n in SCENES]
fig, axs = plt.subplots(2, 4, figsize=(W2, 5.3), gridspec_kw=dict(width_ratios=wr))
for j, nm in enumerate(SCENES):
    P, C = views[nm]; b = RGB[nm]
    for i, x in enumerate((P, C)):
        im = fc(x, b); axs[i, j].imshow(im if nm != "PaviaC" else im[::2, ::2], interpolation="nearest"); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
    axs[0, j].set_title(nm.replace("PaviaU", "Pavia University").replace("PaviaC", "Pavia Centre").replace("IndianPines", "Indian Pines"), fontsize=9)
axs[0, 0].set_ylabel("plain"); axs[1, 0].set_ylabel("encrypted"); fig.subplots_adjust(.04, .01, .995, .95, .06, .03); savefig(fig, "fig_views")
KF = plt.FuncFormatter(lambda x, p: f"{x/1e3:g}")
fig, axs = plt.subplots(2, 3, figsize=(W2, 3.6))
for j, nm in enumerate(("IndianPines", "PaviaU", "Salinas")):
    P, C = views[nm]; b = RGB[nm][0]
    axs[0, j].hist(P[:, :, b].ravel(), 256, color=C1); axs[1, j].hist(C[:, :, b].ravel(), 256, color=C2, range=(0, 65535))
    axs[0, j].set_title(f"({'abc'[j]}) {nm.replace('PaviaU','Pavia University').replace('IndianPines','Indian Pines')}, band {b+1}", loc="left", fontsize=8, pad=2)
    axs[1, j].set_title(f"({'def'[j]}) encrypted", loc="left", fontsize=8, pad=2); axs[1, j].set_xlabel(r"value ($\times 10^3$)")
    for q in (0, 1): axs[q, j].xaxis.set_major_formatter(KF)
axs[0, 0].set_ylabel("count"); axs[1, 0].set_ylabel("count"); fig.tight_layout(h_pad=.6); savefig(fig, "fig_hist")
# scatter of neighbouring values: horizontal neighbours and neighbouring bands (Indian Pines)
P, C = views["IndianPines"]; g = np.random.default_rng(0); i = g.integers(0, 145, 3000); j = g.integers(0, 144, 3000); b = g.integers(0, 199, 3000)
fig, axs = plt.subplots(1, 4, figsize=(W2, 2.3))
for t, (x, y, lab) in enumerate(((P[i, j, b], P[i, j+1, b], "plain, horizontal"), (C[i, j, b], C[i, j+1, b], "encrypted, horizontal"), (P[i, j, b], P[i, j, b+1], "plain, spectral"), (C[i, j, b], C[i, j, b+1], "encrypted, spectral"))):
    axs[t].scatter(x, y, s=.3, color=(C1 if t % 2 == 0 else C2), rasterized=True); axs[t].set_title(f"({'abcd'[t]}) {lab}", fontsize=7.5, loc="left", pad=2); axs[t].tick_params(labelsize=7); axs[t].xaxis.set_major_formatter(KF); axs[t].yaxis.set_major_formatter(KF); axs[t].set_xlabel(r"value ($\times 10^3$)", fontsize=8)
axs[0].set_ylabel(r"neighbour ($\times 10^3$)", fontsize=8)
fig.tight_layout(w_pad=.5); savefig(fig, "fig_scatter")
