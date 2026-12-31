# Bifurcation diagrams of all four variables against every parameter, coloured by the number of positive exponents.
from common import *; from grm import orbit, les_many
D = np.r_[K0, A0, CC0]; P = [(f"k_{i+1}", i, 0., 100.) for i in range(4)] + [("a", 4, 0., 10.), ("c", 5, .05, 6.)]
H = [plt.Line2D([], [], marker="s", ls="", color=c, ms=5) for c in PC]; lab = ["regular (no positive LE)", "chaos (1 positive LE)", "hyperchaos (2 positive LEs)", "hyperchaos (3 positive LEs)", "hyperchaos (4 positive LEs)"]
def run(Q, N=3000): n = len(Q); return les_many(Q[:, :4].copy(), Q[:, 4].copy(), Q[:, 5].copy(), np.tile(U0, (n, 1)), N, 300)
counts = {}
def leg(fig, ks, y=1.0):
    pres = sorted(set(int(q) for q in np.unique(ks))); fig.legend([H[q] for q in pres], [lab[q] for q in pres], ncol=len(pres), loc="upper center", frameon=False, bbox_to_anchor=(.5, y), fontsize=7.5, columnspacing=1.0, handletextpad=.3)
for part, name in ((P[:4], "fig_bif_k"), (P[4:], "fig_bif_ac")):
    allk = []
    fig, axs = plt.subplots(4, len(part), figsize=(W2 if len(part) == 4 else W2*.62, 5.4), sharey=True, sharex="col", squeeze=False)
    for col, (nm, j, lo, hi) in enumerate(part):
        v = np.linspace(lo, hi, 420); Q = np.tile(D, (420, 1)); Q[:, j] = v; k = (run(Q) > 1e-3).sum(1); counts[nm] = np.bincount(k, minlength=5); print(nm, counts[nm]); allk.append(k)
        X = np.stack([orbit(q[:4], q[4], q[5], U0, 110, 1000) for q in Q])
        for r in range(4):
            x = axs[r, col]; x.scatter(np.repeat(v, 110), X[:, :, r].ravel(), s=.1, lw=0, color=C1, rasterized=True); x.set_xlim(lo, hi); x.set_ylim(0, 1); x.set_yticks([0, .5, 1])
            if col == 0: x.set_ylabel(f"$u_{r+1}$")
        axs[3, col].set_xlabel(f"${nm}$")
    fig.tight_layout(h_pad=.3, w_pad=.6); savefig(fig, name)
setnum(**{f"bif3_{nm.replace('_','')}": counts[nm][3]/420 for nm in counts})
# route from regular motion: all gains k_i = k together, a = 5, c = 0.5 (contracting volume)
v = np.linspace(0, 6, 700); Q = np.tile(D, (700, 1)); Q[:, :4] = v[:, None]; Q[:, 5] = .5; E = run(Q, 6000); k = (E > 1e-3).sum(1)
fig, ax = plt.subplots(2, 1, figsize=(W2, 3.8), sharex=True)
for i in range(700):
    O = orbit(Q[i, :4], Q[i, 4], Q[i, 5], U0, 150, 2000); ax[0].scatter(np.full(150, v[i]), O[:, 0], s=.25, lw=0, color=PC[k[i]], rasterized=True)
for j, cc in enumerate((C1, C2, C3, C4)): ax[1].plot(v, E[:, j], color=cc, lw=.9, label=rf"$\lambda_{j+1}$")
ax[1].plot(v, np.full(700, np.log(.5)), color="0.5", ls=":", lw=1, label=r"mean $\ln c$"); ax[1].axhline(0, color="0.6", lw=.5); ax[1].set_ylim(-12, 4); ax[1].legend(ncol=5, loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8, borderaxespad=.1, columnspacing=1.0)
ax[0].set_ylabel("$u_1$"); ax[1].set_ylabel("exponents"); ax[1].set_xlabel("$k_1=k_2=k_3=k_4=k$  ($a=5$, $c=0.5$)"); ax[0].set_title("(a)", loc="left", fontsize=9, pad=2); ax[1].set_title("(b)", loc="left", fontsize=9, pad=2); ax[1].set_xlim(0, 6)
leg(fig, k); fig.tight_layout(h_pad=.8, rect=(0, 0, 1, .94)); savefig(fig, "fig_route")
first = [float(v[np.argmax(k >= j)]) if (k >= j).any() else -1 for j in (1, 2, 3)]; print("route: first k with 1,2,3 positive", first, "regular fraction", (k == 0).mean())
setnum(route1=first[0], route2=first[1], route3=first[2])
