# Chosen-plaintext attack on the rebuilt cipher of Villasenor et al., and the same attack on GRM-HSI.
from common import *; from schemes import Villasenor, VKEY, to8; from cipher import encrypt; import time
rows = []
def attack(enc, C, shape):
    """Two adaptively chosen 8-bit cubes. Z = enc(0) = S(M) groups the positions by mask value (equal Z means equal M).
    The second cube puts the values 0..255 on 256 positions of every group; its output is a full codebook per group."""
    Z = enc(np.zeros(shape, np.uint8)); zf = Z.ravel(); Q = np.zeros(zf.size, np.uint8); book = np.full((256, 256), -1, np.int64); pos = {}
    for z in range(256):
        idx = np.flatnonzero(zf == z)
        if len(idx) >= 256: pos[z] = idx[:256]; Q[idx[:256]] = np.arange(256, dtype=np.uint8)
    R = enc(Q.reshape(shape)).ravel()
    for z, idx in pos.items(): book[z, R[idx]] = np.arange(256)          # book[group, cipher value] = plain value
    return book[zf, C.ravel()].reshape(shape)
for nm in ("IndianPines", "PaviaU", "Salinas"):
    P, gt = load_scene(nm); I = to8(P); V = Villasenor(VKEY, P.shape); C = V.enc(I)
    t = time.time(); Ihat = attack(V.enc, C, P.shape); dt = time.time() - t
    ok = float((Ihat == I).mean()); rows.append([nm, "Villase\\~nor et al. \\cite{villasenor2019}", "2", f"{100*ok:.2f}", f"{dt:.2f}"]); print(nm, "Villasenor recovered", ok, dt)
    # same idea against GRM-HSI with the nonce reused for every query (the worst case): guess x = inv(C xor ...)
    if nm == "IndianPines":
        Co = encrypt(P, KEY, NONCE); Zo = encrypt(np.zeros_like(P), KEY, NONCE)
        # the attacker's best analogue: subtract the zero-cube ciphertext and read the difference as the plaintext
        guess = (Co.astype(np.int64) - Zo) % 65536; ok2 = float((guess == P).mean())
        g = (Co ^ Zo); ok3 = float((g == P).mean())
        rows.append([nm, "GRM-HSI, nonce reused", "2", f"{100*max(ok2, ok3):.4f}", "--"]); print("ours recovered", ok2, ok3)
        setnum(ours_cpa=max(ok2, ok3))
write_table("t_cpa", "Chosen-plaintext attack: share of plain values recovered without the key.", "tab:cpa", ["Scene", "Cipher", "Chosen cubes", "Recovered (\\%)", "Time (s)"], rows, "llrrr",
            "Villase\\~nor et al.: the all-zero cube, then one cube chosen after seeing its output (Section~\\ref{sec:attacks}). GRM-HSI: the zero cube is encrypted under the same key and nonce, and both subtraction and XOR are tried. Chance level is $2^{-16}=0.0015\\%$.")
