# Leakage bench: how much land cover can an attacker read from each kind of encrypted cube?
# Attackers: random forest and a 1D CNN trained on 10% of labelled pixels (supervised), and k-means (no labels, ARI).
from common import *; from cipher import encrypt; from schemes import *
from sklearn.ensemble import RandomForestClassifier; from sklearn.cluster import KMeans; from sklearn.metrics import accuracy_score, adjusted_rand_score
import torch, torch.nn as nn; torch.set_num_threads(4)
def split(y, seed=1):
    lab = np.where(y > 0)[0]; p = np.random.default_rng(seed).permutation(lab); n = len(lab)//10; return p[:n], p[n:]
def rf(X, y, tr, te): return accuracy_score(y[te], RandomForestClassifier(200, n_jobs=-1, random_state=0).fit(X[tr], y[tr]).predict(X[te]))
def cnn(X, y, tr, te, ep=60):
    torch.manual_seed(0); X = X.astype(np.float32); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; X = (X - mu)/sd
    B = X.shape[1]; nc = int(y.max()) + 1
    net = nn.Sequential(nn.Conv1d(1, 16, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(8), nn.Flatten(), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, nc))
    opt = torch.optim.Adam(net.parameters(), 1e-3); Xt = torch.tensor(X[tr])[:, None]; yt = torch.tensor(y[tr].astype(np.int64))
    for e in range(ep):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            b = perm[i:i+128]; opt.zero_grad(); nn.functional.cross_entropy(net(Xt[b]), yt[b]).backward(); opt.step()
    with torch.no_grad(): pr = net(torch.tensor(X[te])[:, None]).argmax(1).numpy()
    return accuracy_score(y[te], pr)
def km(X, y):
    m = y > 0; return adjusted_rand_score(y[m], KMeans(int(y.max()), n_init=4, random_state=0).fit(X[m].astype(float)).labels_)
def bdiff(C):
    D = (C[:, 1:].astype(np.int64) - C[:, :1]) % 65536; return np.where(D > 32767, D - 65536, D)
res = {}; selrows = []
for nm in ("IndianPines", "PaviaU", "Salinas"):
    P, gt = load_scene(nm); H, W, B = P.shape; X = P.reshape(-1, B).astype(np.int64); X = np.where(X > 32767, X - 65536, X) if nm == "Salinas" else X
    y = gt.ravel(); tr, te = split(y); chance = np.bincount(y[te]).max()/len(te); r = {"chance": chance}
    r["plain"] = (rf(X, y, tr, te), cnn(X, y, tr, te), km(X, y))
    # selective encryption: four rules, 90% of bands encrypted (and 50%, 80%, 95% for the variance rule)
    for rule in ("variance", "entropy", "random", "block"):
        for frac in ((.5, .8, .9, .95) if rule == "variance" else (.9,)):
            keep = selective(P, frac, rule); r[f"sel_{rule}_{frac}"] = (rf(X[:, keep], y, tr, te), cnn(X[:, keep], y, tr, te) if frac == .9 else np.nan, km(X[:, keep], y) if frac == .9 else np.nan)
    # one 2D key matrix for all bands (shuffled): attacker uses differences between bands; labels are moved with the pixel shuffle
    Cs, pp, bp = shared_matrix(P); Dd = bdiff(Cs); ys = y[pp]; trs, tes = split(ys)
    r["shared_raw"] = (rf(Cs, ys, trs, tes), np.nan, km(Cs, ys)); r["shared_diff"] = (rf(Dd, ys, trs, tes), cnn(Dd, ys, trs, tes), km(Dd, ys))
    # Villasenor et al.: 8-bit cube, ciphertext only
    V = Villasenor(VKEY, P.shape); Cv = V.enc(to8(P)).reshape(-1, B); r["villasenor"] = (rf(Cv, y, tr, te), cnn(Cv, y, tr, te), km(Cv, y))
    # this work
    Co = encrypt(P, KEY, NONCE).reshape(-1, B); r["ours"] = (rf(Co, y, tr, te), cnn(Co, y, tr, te), km(Co, y)); r["ours_diff"] = (rf(bdiff(Co), y, tr, te), np.nan, km(bdiff(Co), y))
    res[nm] = r; print(nm, {k: (np.round(v, 3) if not isinstance(v, float) else round(v, 3)) for k, v in r.items()})
json.dump({k: {kk: (list(map(float, vv)) if not isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in res.items()}, open("nums/10_leakage_all.json", "w"), indent=1)
def f3(v): return "--" if (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}".replace("-0.000", "0.000")
rows = []
for key, lab in (("plain", "Plain cube (reference)"), ("sel_variance_0.9", "Selective, 90\\% of bands encrypted (variance rule)"), ("sel_random_0.9", "Selective, 90\\% encrypted (random bands)"),
                 ("shared_raw", "One key matrix for all bands, raw values"), ("shared_diff", "One key matrix for all bands, band differences"), ("villasenor", "Villase\\~nor et al. \\cite{villasenor2019} (8 bit)"),
                 ("ours", "GRM-HSI (this work)"), ("ours_diff", "GRM-HSI, band differences")):
    row = [lab]
    for nm in ("IndianPines", "PaviaU", "Salinas"): row += [f3(res[nm][key][0]), f3(res[nm][key][1]), f3(res[nm][key][2])]
    rows.append(row)
rows.append(["Chance level (largest class)"] + sum([[f3(res[nm]["chance"]), f3(res[nm]["chance"]), "0"] for nm in ("IndianPines", "PaviaU", "Salinas")], []))
write_table("t_leak", "Land cover read from encrypted cubes by three attackers.", "tab:leak",
            ["Cube given to the attacker", "RF", "CNN", "ARI", "RF", "CNN", "ARI", "RF", "CNN", "ARI"], rows, "lrrrrrrrrr",
            "Columns in groups of three: Indian Pines, Pavia University, Salinas. RF and CNN: overall accuracy of a random forest and a small 1D CNN trained on 10\\% of the labelled pixels. ARI: agreement of k-means clusters with the true classes (0 = none, 1 = perfect).")
rows = []
for frac in (.5, .8, .9, .95):
    rows.append([f"{int(frac*100)}\\% (variance)"] + [f3(res[nm][f"sel_variance_{frac}"][0]) for nm in ("IndianPines", "PaviaU", "Salinas")])
for rule in ("entropy", "random", "block"): rows.append([f"90\\% ({rule})"] + [f3(res[nm][f"sel_{rule}_0.9"][0]) for nm in ("IndianPines", "PaviaU", "Salinas")])
rows.append(["Plain cube"] + [f3(res[nm]["plain"][0]) for nm in ("IndianPines", "PaviaU", "Salinas")]); rows.append(["Chance level"] + [f3(res[nm]["chance"]) for nm in ("IndianPines", "PaviaU", "Salinas")])
write_table("t_selective", "Random-forest accuracy from the bands left plain by selective encryption.", "tab:selective", ["Bands encrypted (rule)", "Indian Pines", "Pavia University", "Salinas"], rows, "lrrr",
            "Rules: variance and entropy encrypt the bands with the largest values; random encrypts randomly chosen bands; block encrypts one contiguous run of bands.")
# figure: land-cover maps the attacker obtains (Pavia University, random forest on all pixels)
P, gt = load_scene("PaviaU"); B = P.shape[2]; X = P.reshape(-1, B).astype(np.int64); y = gt.ravel(); tr, te = split(y)
def mapof(F):
    m = RandomForestClassifier(200, n_jobs=-1, random_state=0).fit(F[tr], y[tr]); M = m.predict(F).reshape(gt.shape).astype(float); M[gt == 0] = np.nan; return M
Cs, pp, bp = shared_matrix(P); Dd = bdiff(Cs); Dd0 = np.zeros_like(Dd); Dd0[pp] = Dd      # undo the pixel shuffle only for display
keep = selective(P, .9, "variance"); Co = encrypt(P, KEY, NONCE).reshape(-1, B)
maps = [("(a) ground truth", np.where(gt == 0, np.nan, gt)), ("(b) plain cube", mapof(X)), ("(c) selective, 90%", mapof(X[:, keep])), ("(d) shared key, differences", mapof(Dd0)), ("(e) GRM-HSI", mapof(Co))]
from matplotlib.colors import ListedColormap
cm = ListedColormap(["#0072B2", "#E69F00", "#009E73", "#F0E442", "#56B4E9", "#D55E00", "#CC79A7", "#000000", "#999999"])
fig, axs = plt.subplots(1, 5, figsize=(W2, 2.75))
for a, (t, M) in zip(axs, maps): a.imshow(M, cmap=cm, vmin=.5, vmax=9.5, interpolation="nearest"); a.set_title(t, fontsize=7, loc="left", pad=2); a.set_xticks([]); a.set_yticks([])
names = ["Asphalt", "Meadows", "Gravel", "Trees", "Metal sheets", "Bare soil", "Bitumen", "Bricks", "Shadows"]
fig.legend([plt.Line2D([], [], marker="s", ls="", color=cm(i), ms=5) for i in range(9)], names, ncol=9, loc="lower center", frameon=False, fontsize=6.5, handletextpad=.2, columnspacing=.8)
fig.subplots_adjust(.005, .08, .995, .94, .04, 0); savefig(fig, "fig_leakmaps")
