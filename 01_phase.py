# Phase portraits of the 4D-GRM at the default point, and the time series of u1.
from common import *; from grm import orbit
O = orbit(K0, A0, CC0, U0, 30000, 1000)
w0 = orbit(K0, A0, CC0, U0, 1, 999)[0]; O[:40] = orbit(K0, A0, CC0, w0, 40, 0)
fig = plt.figure(figsize=(W2, 5.0))
for t, (i, j, l) in enumerate(((0, 1, 2), (1, 2, 3), (0, 2, 3))):
    ax = fig.add_subplot(2, 3, t+1, projection="3d"); ax.scatter(O[:6000, i], O[:6000, j], O[:6000, l], s=.4, color=C1, lw=0, rasterized=True)
    style3d(ax, f"$u_{i+1}$", f"$u_{j+1}$", f"$u_{l+1}$"); ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1]); ax.set_zticks([0, .5, 1]); ax.view_init(22, -60); ax.set_title(f"({'abc'[t]})", fontsize=9, pad=-2)
for t, (i, j) in enumerate(((0, 1), (2, 3))):
    ax = fig.add_subplot(2, 3, 4+t); ax.scatter(O[:12000, i], O[:12000, j], s=.3, color=C1, lw=0, rasterized=True); ax.set_xlabel(f"$u_{i+1}$"); ax.set_ylabel(f"$u_{j+1}$"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_title(f"({'de'[t]})", loc="left", fontsize=9, pad=2)
ax = fig.add_subplot(2, 3, 6); ax.plot(np.arange(40), O[:40, 0], color=C1, lw=.8, marker='o', ms=2, label=r"start $\mathbf{u}$"); ax.plot(np.arange(40), orbit(K0, A0, CC0, w0 + np.array([1e-12, 0, 0, 0]), 40, 0)[:, 0], color=C2, lw=.8, ls="--", marker='s', ms=2, label=r"start $\mathbf{u}+10^{-12}$")
ax.set_xlabel("iteration $n$"); ax.set_ylabel("$u_1$"); ax.set_title("(f)", loc="left", fontsize=9, pad=2); ax.set_ylim(0, 1); ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=7, handlelength=1.6, columnspacing=.8, borderaxespad=.1)
fig.tight_layout(w_pad=1.0, h_pad=1.0); savefig(fig, "fig_phase")
# where do two orbits 1e-12 apart separate?
w = orbit(K0, A0, CC0, U0, 1, 1000)[0]; a = orbit(K0, A0, CC0, w, 60, 0); b = orbit(K0, A0, CC0, w + np.array([1e-12, 0, 0, 0]), 60, 0)
sep = int(np.argmax(np.abs(a - b).max(1) > .1)); print("orbits 1e-12 apart differ by >0.1 after", sep, "steps"); setnum(sep=sep)
# histogram uniformity of each variable
for j in range(4):
    h = np.histogram(O[:, j], 50, (0, 1))[0]; print("u%d chi2/df" % (j+1), ((h - h.mean())**2/h.mean()).sum()/49)
