# Writes tex/numbers.tex: every single number quoted in the text, read from nums/*.json.
import json, glob, os
N = {}
for f in glob.glob(os.path.join(os.path.dirname(__file__), "nums", "*.json")):
    if "leakage_all" in f: continue
    N.update(json.load(open(f)))
L = json.load(open(os.path.join(os.path.dirname(__file__), "nums", "10_leakage_all.json")))
def m(name, v): return f"\\newcommand{{\\{name}}}{{{v}}}\n"
s = ""
s += m("LOne", f"{N['l1']:.3f}") + m("LTwo", f"{N['l2']:.3f}") + m("LThree", f"{N['l3']:.3f}") + m("LFour", f"{N['l4']:.3f}") + m("LSum", f"{N['lsum']:.4f}")
s += m("SepSteps", int(N["sep"])) + m("NFix", f"{int(N['nfix']):,}") + m("RhoMin", f"{N['rhomin']:.1f}")
s += m("BifA", f"{100*N['bif3_a']:.1f}") + m("BifK", f"{100*N['bif3_k1']:.1f}") + m("RouteTwo", f"{N['route2']:.2f}") + m("RouteThree", f"{N['route3']:.2f}")
s += m("LeMinA", f"{N['lemin_a']:.2f}") + m("PlaneMin", f"{N['plane_min']:.2f}") + m("LeMinK", f"{min(N['lemin_k1'],N['lemin_k2'],N['lemin_k3'],N['lemin_k4']):.2f}")
s += m("SampEn", f"{N['sampen']:.3f}") + m("PermEn", f"{N['pe']:.4f}") + m("KZeroOne", f"{N['k01']:.4f}")
s += m("KdN", f"{int(N['kd_n']):,}") + m("KdFrac", f"{100*N['kd_frac3']:.0f}") + m("KdMin", f"{N['kd_min3']:.2f}") + m("KdMean", f"{N['kd_mean3']:.2f}") + m("KdGap", f"{N['kd_l1gap']:.2f}") + m("KdKY", f"{N['kd_ky']:.2f}")
s += m("NpcrMean", f"{N['npcr_mean']:.4f}") + m("UaciMean", f"{N['uaci_mean']:.3f}") + m("KeyNpcr", f"{N['key_npcr']:.4f}") + m("KeyDec", f"{N['key_dec']:.4f}") + m("NonceNpcr", f"{N['nonce_npcr']:.4f}")
s += m("FlipWrong", int(N["flip_mean"])) + m("SpeedOne", f"{N['speed1']:.0f}") + m("SpeedFour", f"{N['speed4']:.0f}") + m("SpeedAES", f"{N['speed_AES']:,.0f}") + m("SpeedCha", f"{N['speed_Cha']:,.0f}") + m("AESRatio", f"{N['speed_AES']/N['speed4']:.0f}")
s += m("RNine", f"{100*N['r09']:.0f}") + m("VillaNpcr", f"{N['villa_npcr_IndianPines']:.5f}")
for sc, ab in (("IndianPines", "IP"), ("PaviaU", "PU"), ("Salinas", "SA")):
    r = L[sc]
    s += m(f"Plain{ab}", f"{r['plain'][0]:.3f}") + m(f"Chance{ab}", f"{r['chance']:.3f}") + m(f"SelNine{ab}", f"{r['sel_variance_0.9'][0]:.3f}") + m(f"SelNineFive{ab}", f"{r['sel_variance_0.95'][0]:.3f}")
    s += m(f"SelRand{ab}", f"{r['sel_random_0.9'][0]:.3f}") + m(f"Shared{ab}", f"{r['shared_diff'][0]:.3f}") + m(f"SharedRaw{ab}", f"{r['shared_raw'][0]:.3f}") + m(f"Villa{ab}", f"{r['villasenor'][0]:.3f}") + m(f"Ours{ab}", f"{r['ours'][0]:.3f}")
    s += m(f"SharedARI{ab}", f"{r['shared_diff'][2]:.3f}") + m(f"PlainARI{ab}", f"{r['plain'][2]:.3f}")
open(os.path.join(os.path.dirname(__file__), "..", "tex", "numbers.tex"), "w").write(s)
print(s)
# copy tables and figures into the LaTeX folder with readable scene names
import shutil
T = os.path.join(os.path.dirname(__file__), "..", "tex")
NICE = [("IndianPines", "Indian Pines"), ("PaviaU", "Pavia University"), ("PaviaC", "Pavia Centre"), ("$-$0.0000", "0.0000")]
for f in glob.glob(os.path.join(os.path.dirname(__file__), "tables", "*.tex")):
    s = open(f).read()
    for a, b in NICE: s = s.replace(a, b)
    open(os.path.join(T, "tables", os.path.basename(f)), "w").write(s)
for f in glob.glob(os.path.join(os.path.dirname(__file__), "figs", "*.pdf")): shutil.copy(f, os.path.join(T, "figures"))
