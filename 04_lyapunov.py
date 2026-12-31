# Lyapunov exponents against every parameter (4 x 6 grid), the exact sum, and surfaces of the smallest positive exponent.
from common import *; from grm import les_many
D = np.r_[K0, A0, CC0]; P = [(f"k_{i+1}", i, 0., 100.) for i in range(4)] + [("a", 4, 0., 10.), ("c", 5, .05, 6.)]
def run(Q, N=4000): n = len(Q); return les_many(Q[:, :4].copy(), Q[:, 4].copy(), Q[:, 5].copy(), np.tile(U0, (n, 1)), N, 300)
fig, axs = plt.subplots(4, 6, figsize=(W2, 5.6), sharex="col"); res = {}
for col, (nm, j, lo, hi) in enumerate(P):
    v = np.linspace(lo, hi, 300); Q = np.tile(D, (300, 1)); Q[:, j] = v; E = run(Q); res[nm] = (v, E)
    err = np.abs(E.sum(1) - 4*np.log(Q[:, 5])).max(); print(nm, "min l3", E[:, 2].min(), "at", v[E[:, 2].argmin()], "max |sum - 4 ln c|", err)
    for r, cc in enumerate((C1, C2, C3, C4)):
        x = axs[r, col]; x.plot(v, E[:, r], color=cc, lw=.8, label=rf"$\lambda_{r+1}$"); x.yaxis.set_major_locator(plt.MaxNLocator(4)); x.axhline(0, color="0.6", lw=.5); x.set_xlim(lo, hi); x.tick_params(labelsize=6.5)
        if r == 0: x.plot(v, np.log(Q[:, 5]), color="k", ls="--", lw=.7, label=r"proved lower bound $\ln c$ of $\lambda_1$")    # proved: lambda_1 >= ln c
        if col == 0: x.set_ylabel(rf"$\lambda_{r+1}$")
    axs[3, col].set_xlabel(f"${nm}$")
    setnum(**{"lemin_" + nm.replace("_", ""): E[:, 2][v > (0 if j == 4 else 5)].min()})
hh = [axs[r, 0].get_lines()[0] for r in range(4)] + [axs[0, 0].get_lines()[2]]; fig.legend(hh, [h.get_label() for h in hh], ncol=5, loc="upper center", frameon=False, fontsize=8)
fig.tight_layout(h_pad=.25, w_pad=.35, rect=(0, 0, 1, .96)); savefig(fig, "fig_le_grid")
# all exponents of one parameter together, with the exact mean ln c  (2 x 3)
fig, axs = plt.subplots(2, 3, figsize=(W2, 4.0))
for ax, (nm, j, lo, hi), t in zip(axs.ravel(), P, "abcdef"):
    v, E = res[nm]
    for r, cc in enumerate((C1, C2, C3, C4)): ax.plot(v, E[:, r], color=cc, lw=.9, label=rf"$\lambda_{r+1}$")
    c = np.full(len(v), CC0) if j != 5 else v; ax.plot(v, np.log(c), color="0.3", ls=":", lw=1, label=r"exact mean $\ln c$")
    ax.axhline(0, color="0.6", lw=.5); ax.set_xlim(lo, hi); ax.set_xlabel(f"${nm}$"); ax.set_title(f"({t})", loc="left", fontsize=9, pad=2)
for a in axs[:, 0]: a.set_ylabel("exponents")
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, ncol=5, loc="upper center", frameon=False); fig.tight_layout(rect=(0, 0, 1, .95)); savefig(fig, "fig_le")
# parameter planes: smallest positive exponent lambda_3 as 3D surfaces
fig = plt.figure(figsize=(W2*.86, 5.4)); G = 40; planes = ((0, 1), (0, 4), (4, 5), (2, 5)); zmin = 9
for t, (i, j) in enumerate(planes):
    lo_i, hi_i = (5, 100) if i < 4 else ((.5, 10) if i == 4 else (.5, 6)); lo_j, hi_j = (5, 100) if j < 4 else ((.5, 10) if j == 4 else (.5, 6))
    U_, V_ = np.meshgrid(np.linspace(lo_i, hi_i, G), np.linspace(lo_j, hi_j, G)); Q = np.tile(D, (G*G, 1)); Q[:, i] = U_.ravel(); Q[:, j] = V_.ravel(); Z = run(Q, 2500)[:, 2].reshape(G, G); zmin = min(zmin, Z.min())
    print(P[i][0], P[j][0], "min l3", Z.min(), "frac <= 0", (Z <= 1e-3).mean())
    ax = fig.add_subplot(2, 2, t+1, projection="3d"); ax.plot_surface(U_, V_, Z, cmap="cividis", lw=0, rcount=G, ccount=G)
    style3d(ax, f"${P[i][0]}$", f"${P[j][0]}$", r"$\lambda_3$"); ax.tick_params(labelsize=7, pad=-2); ax.xaxis.labelpad = 4; ax.yaxis.labelpad = 4; ax.zaxis.labelpad = -2; ax.zaxis.set_major_locator(plt.MaxNLocator(4)); ax.zaxis.set_major_formatter(plt.FormatStrFormatter("%.1f")); ax.view_init(24, -125); ax.set_title(f"({'abcd'[t]})", fontsize=9, pad=-4)
fig.subplots_adjust(.0, .03, .96, .97, .02, .1); savefig(fig, "fig_le3d"); setnum(plane_min=zmin)
