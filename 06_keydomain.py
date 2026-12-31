# The key domain: exponents at 20,000 parameter sets drawn exactly as the cipher draws them (SHAKE-256 of random keys).
from common import *; from grm import les_many; from cipher import schedule
g = np.random.default_rng(7); n = 20000; K = np.empty((n, 4)); A = np.empty(n); C = np.empty(n); U = np.empty((n, 4))
for i in range(n):
    k, a, c, u0, *_ = schedule(g.bytes(32), g.bytes(16), (145, 145, 200)); K[i] = k; A[i] = a; C[i] = c; U[i] = u0
E = les_many(K, A, C, U, 3000, 1000); npos = (E > 1e-3).sum(1); err = np.abs(E.sum(1) - 4*np.log(C)).max()
print("positive counts", np.bincount(npos, minlength=5), "min l3", E[:, 2].min(), "mean l3", E[:, 2].mean(), "max |sum-4ln c|", err, "min l1 - ln c", (E[:, 0]-np.log(C)).min())
setnum(kd_n=n, kd_frac3=(npos == 3).mean(), kd_min3=E[:, 2].min(), kd_mean3=E[:, 2].mean(), kd_sumerr=err, kd_l1gap=(E[:, 0]-np.log(C)).min(), kd_ky=float(np.mean(3 + E[:, :3].sum(1)/np.abs(E[:, 3]))))
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.3))
for j, cc in enumerate((C1, C2, C3)): ax[0].hist(E[:, j], 80, color=cc, alpha=.75, label=rf"$\lambda_{j+1}$")
ax[0].legend(frameon=False); ax[0].set_xlabel("exponent"); ax[0].set_ylabel("count")
ax[1].hist(E[:, 3], 80, color=C4); ax[1].set_xlabel(r"$\lambda_4$")
ax[2].scatter(C, E.sum(1), s=.3, color=C1, rasterized=True); cc = np.linspace(1.5, 5, 50); ax[2].plot(cc, 4*np.log(cc), "k--", lw=.8, label=r"$4\ln c$"); ax[2].set_xlabel("$c$"); ax[2].set_ylabel(r"$\sum_i\lambda_i$"); ax[2].legend(frameon=False)
for a, t in zip(ax, "abc"): a.set_title(f"({t})", loc="left", fontsize=9, pad=2)
fig.tight_layout(); savefig(fig, "fig_keydomain")
