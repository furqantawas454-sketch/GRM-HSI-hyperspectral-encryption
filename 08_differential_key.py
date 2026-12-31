# Differential test (one changed bit of the plain cube), key and nonce sensitivity, and wrong-key decryption.
from common import *; from cipher import encrypt, decrypt; from scipy.stats import norm
def nu(a, b): return 100*np.mean(a != b), 100*np.mean(np.abs(a.astype(float)-b))/65535
F = 65535; g = np.random.default_rng(5); rows = []; allN = []; allU = []
for nm, T in (("IndianPines", 30), ("PaviaU", 20), ("Salinas", 20), ("PaviaC", 5)):
    P, gt = load_scene(nm); C = encrypt(P, KEY, NONCE); n = P.size; Ns, Us = [], []
    for t in range(T):
        Q = P.copy(); i, j, b = g.integers(0, P.shape[0]), g.integers(0, P.shape[1]), g.integers(0, P.shape[2]); Q[i, j, b] ^= np.uint16(1 << int(g.integers(0, 16)))
        a, u = nu(C, encrypt(Q, KEY, NONCE)); Ns.append(a); Us.append(u)
    Nc = 100*(F - norm.ppf(.95)*np.sqrt(F/n))/(F+1); mu = 100*(F+2)/(3*F+3); sg = 100*np.sqrt((F+2)*(F*F+2*F+3)/(18*(F+1)**2*F*n))
    rows.append([nm, T, f"{np.mean(Ns):.5f}", f"{np.min(Ns):.5f}", f"{Nc:.5f}", f"{np.mean(Us):.4f}", f"{mu-1.96*sg:.4f}--{mu+1.96*sg:.4f}"])
    print(rows[-1]); allN += Ns; allU += Us
    setnum(**{f"npcr_{nm}": np.mean(Ns), f"uaci_{nm}": np.mean(Us), f"npcrmin_{nm}": np.min(Ns)})
setnum(npcr_mean=np.mean(allN), uaci_mean=np.mean(allU), npcr_ideal=100*F/(F+1), uaci_ideal=100*(F+2)/(3*F+3))
write_table("t_npcr", "NPCR and UACI after one changed bit of the plain cube.", "tab:npcr", ["Scene", "Trials", "NPCR mean (\\%)", "NPCR min (\\%)", "NPCR critical (\\%)", "UACI mean (\\%)", "UACI 95\\% range (\\%)"], rows, "lrrrrrr",
            "One random bit of one random value is flipped in each trial; key and nonce stay the same. Ideal values for 16-bit data: NPCR 99.99847\\%, UACI 33.33384\\%. Critical values follow Wu et al. \\cite{wu2011npcr} with $F=65535$ at $\\alpha=0.05$.")
# key and nonce sensitivity (Indian Pines)
P, gt = load_scene("IndianPines"); C = encrypt(P, KEY, NONCE); kr = []; wr = []; nr = []
for bit in range(0, 256, 8):
    k2 = bytearray(KEY); k2[bit//8] ^= 1 << (bit % 8); k2 = bytes(k2)
    kr.append(nu(C, encrypt(P, k2, NONCE))); wr.append(nu(P, decrypt(C, k2, NONCE)))
for bit in range(0, 128, 8):
    n2 = bytearray(NONCE); n2[bit//8] ^= 1 << (bit % 8); nr.append(nu(C, encrypt(P, KEY, bytes(n2))))
kr, wr, nr = np.array(kr), np.array(wr), np.array(nr)
print("key: cipher change", kr.mean(0), kr.min(0), "wrong-key decryption", wr.mean(0), "nonce", nr.mean(0))
rows = [["One key bit changed, encryption", len(kr), f"{kr[:, 0].mean():.5f}", f"{kr[:, 0].min():.5f}", f"{kr[:, 1].mean():.4f}"],
        ["One key bit changed, decryption", len(wr), f"{wr[:, 0].mean():.5f}", f"{wr[:, 0].min():.5f}", f"{wr[:, 1].mean():.4f}"],
        ["One nonce bit changed, encryption", len(nr), f"{nr[:, 0].mean():.5f}", f"{nr[:, 0].min():.5f}", f"{nr[:, 1].mean():.4f}"]]
write_table("t_keysens", "Key and nonce sensitivity on Indian Pines.", "tab:keysens", ["Test", "Trials", "Changed values, mean (\\%)", "min (\\%)", "UACI (\\%)"], rows, "lrrrr",
            "Encryption: the two encrypted cubes are compared. Decryption: the cube decrypted with the changed key is compared with the plain cube.")
setnum(key_npcr=kr[:, 0].mean(), key_dec=wr[:, 0].mean(), nonce_npcr=nr[:, 0].mean())
