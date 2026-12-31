# Complexity of the 4D-GRM against classic maps and the 2D-CSCM of Bai et al.: sample entropy, permutation entropy, 0-1 test.
from common import *; from grm import orbit
def sampen(x, m=2, r=.2):
    x = np.asarray(x, float); r *= x.std(); n = len(x)
    def cnt(mm):
        T = np.lib.stride_tricks.sliding_window_view(x, mm)[:n-m]; c = 0
        for i in range(len(T)-1): c += (np.abs(T[i+1:]-T[i]).max(1) <= r).sum()
        return c
    return float(-np.log(cnt(m+1)/cnt(m)))
def perm_ent(x, d=5):
    import math
    T = np.lib.stride_tricks.sliding_window_view(x, d); p = np.argsort(T, 1); code = (p*(d**np.arange(d))).sum(1)
    _, c = np.unique(code, return_counts=True); q = c/c.sum(); return float(-(q*np.log(q)).sum()/np.log(math.factorial(d)))
def zero_one(x, nc=100, seed=0):
    g = np.random.default_rng(seed); x = np.asarray(x, float) - np.mean(x); N = len(x); n = np.arange(1, N//10); K = []
    for cc in g.uniform(np.pi/5, 4*np.pi/5, nc):
        p = np.cumsum(x*np.cos(cc*np.arange(1, N+1))); q = np.cumsum(x*np.sin(cc*np.arange(1, N+1)))
        M = np.array([np.mean((p[j:]-p[:-j])**2 + (q[j:]-q[:-j])**2) for j in n]); K.append(np.corrcoef(n, M)[0, 1])
    return float(np.median(K))
def logistic(n, r=4., x=.3):
    o = np.empty(n)
    for i in range(n+500):
        x = r*x*(1-x)
        if i >= 500: o[i-500] = x
    return o
def sine(n, r=1., x=.3):
    o = np.empty(n)
    for i in range(n+500):
        x = r*np.sin(np.pi*x)
        if i >= 500: o[i-500] = x
    return o
def henon(n, a=1.4, b=.3):
    x, y = .1, .1; o = np.empty(n)
    for i in range(n+500):
        x, y = 1 - a*x*x + y, b*x
        if i >= 500: o[i-500] = x
    return o
def cscm(n, mu=5., x=.3, y=.4):
    # 2D-CSCM of Bai et al. (Entropy 2025), as given in their Eq. (2)
    o = np.empty(n)
    for i in range(n+500):
        x, y = (np.sin(np.pi*(2.595*x*(1-x*x) + mu*y*y*np.sin(np.pi*y) + np.cos(4*np.pi*np.arccos(np.clip(y, -1, 1))))),
                np.cos(np.pi*(mu*y*(1-y*y) + 2.3*x*x*np.sin(np.pi*x) + np.cos(4*np.pi*np.arccos(np.clip(x, -1, 1))))))
        if i >= 500: o[i-500] = x
    return o
N = 3000; series = {"Logistic ($r=4$)": logistic(N), "Sine ($r=1$)": sine(N), r"H\'enon": henon(N), "2D-CSCM \\cite{bai2025hsi}": cscm(N),
                    "4D-GRM, $u_1$ (this work)": orbit(K0, A0, CC0, U0, N, 1000)[:, 0]}
rows = []
for nm, x in series.items():
    se, pe, k = sampen(x), perm_ent(x), zero_one(x); rows.append([nm, f"{se:.3f}", f"{pe:.4f}", f"{k:.4f}"]); print(nm, se, pe, k)
setnum(sampen=float(rows[-1][1]), pe=float(rows[-1][2]), k01=float(rows[-1][3]))
write_table("t_complexity", "Complexity of the 4D-GRM and of other chaotic maps, computed with the same code.", "tab:complexity",
            ["Map", "SampEn", "PE", "0--1 test $K$"], rows, "lrrr", "3,000 points per series after 500 (1,000 for the 4D-GRM) warm-up steps. SampEn with $m=2$, $r=0.2\\sigma$; PE of order 5, normalised; $K$ is the median over 100 values of the test frequency.")
