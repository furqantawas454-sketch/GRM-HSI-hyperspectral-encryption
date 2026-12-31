# Errors in the encrypted cube: one flipped bit, lost values and a lost block; how far does the damage spread?
from common import *; from cipher import encrypt, decrypt
def psnr16(a, b, peak):
    m = np.mean((a.astype(float)-b)**2); return float("inf") if m == 0 else float(10*np.log10(peak**2/m))
g = np.random.default_rng(9); rows = []
for nm in ("IndianPines", "PaviaU", "Salinas"):
    P, gt = load_scene(nm); C = encrypt(P, KEY, NONCE); peak = float(P.max()); wrong = []
    for t in range(30):
        D = C.copy(); i, j, b = g.integers(0, P.shape[0]), g.integers(0, P.shape[1]), g.integers(0, P.shape[2]); D[i, j, b] ^= np.uint16(1 << int(g.integers(0, 16)))
        wrong.append(int((decrypt(D, KEY, NONCE) != P).sum()))
    res = [nm, f"{np.mean(wrong):.1f}", int(np.max(wrong))]
    for frac in (.001, .01):
        D = C.copy(); m = g.random(P.shape) < frac; D[m] = 0; R = decrypt(D, KEY, NONCE); res += [f"{100*np.mean(R != P):.2f}"]
    D = C.copy(); D[:64, :64, :] = 0; R = decrypt(D, KEY, NONCE); res += [f"{100*np.mean(R != P):.2f}"]
    rows.append(res); print(res)
    if nm == "IndianPines":
        D = C.copy(); m = g.random(P.shape) < .01; D[m] = 0; R1 = decrypt(D, KEY, NONCE); D = C.copy(); D[:64, :64, :] = 0; R2 = decrypt(D, KEY, NONCE)
        setnum(flip_mean=np.mean(wrong), flip_max=np.max(wrong))
        from importlib import import_module
        b = (50, 27, 17); f = lambda c: np.clip((c[:, :, list(b)].astype(float)-np.percentile(P[:, :, list(b)], 1, axis=(0, 1)))/(np.percentile(P[:, :, list(b)], 99, axis=(0, 1))-np.percentile(P[:, :, list(b)], 1, axis=(0, 1))), 0, 1)
        fig, ax = plt.subplots(1, 3, figsize=(W2*.8, 2.3))
        for a, x, t in zip(ax, (P, R1, R2), ("(a) plain", "(b) 1% of values lost", "(c) 64$\\times$64 block lost")): a.imshow(f(x), interpolation="nearest"); a.set_title(t, fontsize=8, loc="left", pad=2); a.set_xticks([]); a.set_yticks([])
        fig.tight_layout(w_pad=.4); savefig(fig, "fig_loss")
write_table("t_loss", "Decryption after errors in the encrypted cube.", "tab:loss",
            ["Scene", "1 bit flipped: wrong values (mean)", "max", "0.1\\% lost: wrong (\\%)", "1\\% lost: wrong (\\%)", "Block lost: wrong (\\%)"], rows, "lrrrrr",
            "One bit: 30 trials, one random bit of one value flipped. Lost values are set to zero. The block is $64\\times64$ pixels in all bands. The block covers 19.5\\% of Indian Pines, 2.0\\% of Pavia University and 3.7\\% of Salinas.")
