# Speed on the largest scene (Pavia Centre, 1096 x 715 x 102, 160 MB) against AES-256-CTR, ChaCha20 and the rebuilt Villasenor cipher.
from common import *; from cipher import encrypt, decrypt; from schemes import Villasenor, VKEY, to8; import time, numba, os
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
P, gt = load_scene("PaviaC"); MB = P.nbytes/1e6; rows = []
def best(f, r=3):
    t = []
    for _ in range(r): s = time.perf_counter(); f(); t.append(time.perf_counter() - s)
    return min(t)
encrypt(P[:8, :8], KEY, NONCE)
for th in (1, 4):
    numba.set_num_threads(th); te = best(lambda: encrypt(P, KEY, NONCE)); td = best(lambda: decrypt(encrypt(P[:2, :2], KEY, NONCE), KEY, NONCE))
    C = encrypt(P, KEY, NONCE); td = best(lambda: decrypt(C, KEY, NONCE))
    rows.append([f"GRM-HSI, {th} thread{'s' if th > 1 else ''}", f"{te:.2f}", f"{MB/te:.0f}", f"{td:.2f}"]); print(rows[-1]); setnum(**{f"speed{th}": MB/te})
b = P.tobytes()
for nm, alg in (("AES-256-CTR", lambda: algorithms.AES(bytes(32))), ("ChaCha20", lambda: algorithms.ChaCha20(bytes(32), bytes(16)))):
    mode = modes.CTR(bytes(16)) if nm.startswith("AES") else None
    t = best(lambda: Cipher(alg(), mode).encryptor().update(b)); rows.append([nm + " (OpenSSL, 1 thread)", f"{t:.2f}", f"{MB/t:.0f}", f"{t:.2f}"]); print(rows[-1]); setnum(**{f"speed_{nm[:3]}": MB/t})
I = to8(P); t = best(lambda: Villasenor(VKEY, P.shape).enc(I), 2); rows.append(["Villase\\~nor et al. (rebuilt, NumPy, 8 bit)", f"{t:.2f}", f"{I.nbytes/1e6/t:.0f}", "--"]); print(rows[-1])
write_table("t_speed", "Encryption time for Pavia Centre (160 MB).", "tab:speed", ["Cipher", "Encryption (s)", "MB/s", "Decryption (s)"], rows, "lrrr",
            f"{os.cpu_count()}-core virtual machine, Python 3 with Numba; best of three runs. The AES and ChaCha20 rows use the OpenSSL code behind the Python \\texttt{{cryptography}} package with hardware AES instructions. The Villase\\~nor row includes building its masks.")
