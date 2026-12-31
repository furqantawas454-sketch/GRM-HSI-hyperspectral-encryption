# Spectral distance between plain and encrypted spectra: spectral angle (SAM, degrees) and spectral information divergence (SID).
from common import *; from cipher import encrypt
def sam(p, c):
    p = p.astype(float); c = c.astype(float); cos = (p*c).sum(-1)/(np.linalg.norm(p, axis=-1)*np.linalg.norm(c, axis=-1) + 1e-12); return np.degrees(np.arccos(np.clip(cos, -1, 1)))
def sid(p, c):
    p = p.astype(float) + 1e-9; c = c.astype(float) + 1e-9; p /= p.sum(-1, keepdims=True); c /= c.sum(-1, keepdims=True); return (p*np.log(p/c)).sum(-1) + (c*np.log(c/p)).sum(-1)
rows = []
for nm in ("IndianPines", "PaviaU", "Salinas"):
    P, gt = load_scene(nm); X = P.astype(np.int64); X = np.where(X > 32767, X - 65536, X) if nm == "Salinas" else X; X = np.maximum(X, 0); C = encrypt(P, KEY, NONCE)
    s = sam(X, C); d = sid(X, C); rows.append([nm, f"{s[100, 100]:.2f}", f"{s.mean():.2f}", f"{s.min():.2f}", f"{d[100, 100]:.3f}", f"{d.mean():.3f}"]); print(rows[-1])
    setnum(**{f"sam_{nm}": s.mean(), f"sam100_{nm}": s[100, 100]})
write_table("t_sam", "Spectral angle and spectral information divergence between plain and encrypted spectra.", "tab:sam", ["Scene", "SAM at (100,100) ($^\\circ$)", "SAM mean ($^\\circ$)", "SAM min ($^\\circ$)", "SID at (100,100)", "SID mean"], rows, "lrrrrr",
            "SAM is the angle between the two spectra of a pixel \\cite{kruse1993}; SID is the symmetric divergence of the two spectra read as probability distributions \\cite{chang2000sid}. Decrypted spectra give 0 for both.")
