# Common settings: plot style, test images, image measures and table writer.
import numpy as np, matplotlib, os, json
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
 "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
 "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 8,
 "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
 "axes.linewidth": 0.8, "savefig.dpi": 600, "savefig.bbox": "tight", "figure.dpi": 150})
C1, C2, C3, C4, C5 = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"   # Okabe-Ito
RGBC = ["#CC3311", "#009E73", "#0077BB"]
W2 = 7.16; W1 = 3.5

def savefig(fig, name, out="figs/", png=True):
    os.makedirs(out, exist_ok=True)
    fig.savefig(out + name + ".pdf", dpi=300)
    if png: fig.savefig(out + name + ".png", dpi=600)
    plt.close(fig)

# ---------------------------------------------------------------- image helpers
def load(name):
    return np.array(Image.open(f"imgs/{name}.png").convert("RGB"))

def save_png(a, path):
    Image.fromarray(a).save(path)

def npcr_uaci(a, b):
    a = a.astype(np.int16); b = b.astype(np.int16)
    return float(100*np.mean(a != b)), float(100*np.mean(np.abs(a-b))/255)

def entropy(ch):
    h = np.bincount(ch.ravel(), minlength=256)/ch.size; h = h[h > 0]
    return float(-(h*np.log2(h)).sum())

def corr_all(ch):
    ch = ch.astype(float)
    pairs = {"H": (ch[:, :-1], ch[:, 1:]), "V": (ch[:-1, :], ch[1:, :]), "D": (ch[:-1, :-1], ch[1:, 1:])}
    return {k: float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) for k, (a, b) in pairs.items()}

def chisq(ch):
    o = np.bincount(ch.ravel(), minlength=256); e = ch.size/256
    return float(((o-e)**2/e).sum())

def bit_diff(a, b):
    return float(np.unpackbits(np.bitwise_xor(a, b).ravel()).mean())

def psnr(a, b):
    m = np.mean((a.astype(float) - b.astype(float))**2)
    return float("inf") if m == 0 else float(10*np.log10(255**2/m))

def style3d(ax, xl, yl, zl, fs=9):
    """Clean 3D axes: light panes, thin grid, upright z label (same style as the earlier chaos papers)."""
    ax.set_xlabel(xl, labelpad=-4, fontsize=fs); ax.set_ylabel(yl, labelpad=-4, fontsize=fs); ax.set_zlabel(zl, labelpad=-4, fontsize=fs)
    ax.tick_params(labelsize=7, pad=-2)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor("0.7"); a._axinfo["grid"]["linewidth"] = 0.3
    ax.zaxis.set_rotate_label(False); ax.zaxis.label.set_rotation(90); ax.xaxis.set_rotate_label(False); ax.yaxis.set_rotate_label(False)


import sys
os.makedirs(os.path.join(HERE, "nums"), exist_ok=True); os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)

def setnum(**kw):
    """Single numbers used in the text, one file per script."""
    p = os.path.join(HERE, "nums", os.path.basename(sys.argv[0]).replace(".py", ".json"))
    d = json.load(open(p)) if os.path.exists(p) else {}
    d.update({k: (v if isinstance(v, str) else float(v)) for k, v in kw.items()}); json.dump(d, open(p, "w"), indent=1)

def write_table(name, caption, label, header, rows, align=None, note=None):
    align = align or ("l" + "r"*(len(header)-1))
    s = ["\\begin{table}[!htbp]", "\\centering", "\\footnotesize", f"\\caption{{{caption}}}\\label{{{label}}}",
         "\\begin{adjustbox}{max width=\\linewidth}", f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header)+" \\\\", "\\midrule"]
    s += ["\\midrule" if r == "MID" else " & ".join(str(c) for c in r)+" \\\\" for r in rows]
    s += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    if note: s.append(f"\\par\\vspace{{2pt}}\\parbox{{0.95\\linewidth}}{{\\footnotesize {note}}}")
    open(os.path.join(HERE, "tables", name+".tex"), "w").write("\n".join(s+["\\end{table}"])+"\n")

def fmt(x, n=4):
    t = f"{x:.{n}f}"
    if float(t) == 0: t = t.lstrip("-")
    return "$-$"+t[1:] if t[0] == "-" else t

# default parameters of the 4D-GRM map: k1..k4, a, c and the start point
K0 = np.array([20., 30., 40., 50.]); A0 = 5.0; CC0 = 3.0; U0 = np.array([.1, .2, .3, .4])
KEY = bytes.fromhex("3a7f91c25e08d4b60f3d7a21c98e4b57e6122d9a8c431fb06e75a3d859c1f02e")
NONCE = bytes.fromhex("1d2c3b4a5968778695a4b3c2d1e0ff0e")
PC = ["0.45", "#56B4E9", "#009E73", "#E69F00", "#D55E00"]     # colours for 0..4 positive exponents
DATA = os.environ.get("HSI_DATA", os.path.join(HERE, "data"))
SCENES = {"IndianPines": ("Indian_pines_corrected.mat", "indian_pines_corrected", "Indian_pines_gt.mat", "indian_pines_gt"),
          "PaviaU": ("PaviaU.mat", "paviaU", "PaviaU_gt.mat", "paviaU_gt"),
          "Salinas": ("Salinas_corrected.mat", "salinas_corrected", "Salinas_gt.mat", "salinas_gt"),
          "PaviaC": ("Pavia.mat", "pavia", "Pavia_gt.mat", "pavia_gt")}
def load_scene(name):
    """Hyperspectral cube as uint16 (bit pattern kept, so int16 data stay lossless) and its label map."""
    import scipy.io as sio
    f, k, g, gk = SCENES[name]
    cube = sio.loadmat(os.path.join(DATA, f))[k]
    cube = cube.view(np.uint16) if cube.dtype == np.int16 else cube.astype(np.uint16)
    return np.ascontiguousarray(cube), sio.loadmat(os.path.join(DATA, g))[gk]
