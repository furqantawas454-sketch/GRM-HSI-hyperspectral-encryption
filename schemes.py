# Rebuilt designs for the leakage bench.
#  villasenor : C = S(I xor c1(i) xor c2(j) xor c3(k)), 8-bit, piecewise linear chaotic map, no diffusion (Villasenor et al. 2019)
#  selective  : the chosen bands are encrypted, the others stay plain (selective encryption, e.g. Bodke and Chaudhari 2025)
#  shared     : one 2D chaotic key matrix added to every band (mod 2^16), with a pixel and a band shuffle
import numpy as np
from numba import njit

@njit(cache=True)
def plm(x, mu, n, skip=1000):
    out = np.empty(n)
    for t in range(n + skip):
        y = x if x < .5 else 1 - x
        y = y/mu if y < mu else (y - mu)/(.5 - mu)
        x = y
        if t >= skip: out[t-skip] = x
    return out

def q8(s): return (np.floor(s*1e6).astype(np.int64) % 256).astype(np.uint8)

class Villasenor:
    def __init__(s, key, shape):
        (x1, m1), (x2, m2), (x3, m3), (x4, m4) = key; H, W, B = shape
        s.c1 = q8(plm(x1, m1, H)); s.c2 = q8(plm(x2, m2, W)); s.c3 = q8(plm(x3, m3, B))
        s.S = np.argsort(plm(x4, m4, 256)).astype(np.uint8); s.Si = np.argsort(s.S).astype(np.uint8)
        s.M = s.c1[:, None, None] ^ s.c2[None, :, None] ^ s.c3[None, None, :]
    def enc(s, I): return s.S[I ^ s.M]
    def dec(s, C): return s.Si[C] ^ s.M
VKEY = [(0.123, 0.31), (0.456, 0.27), (0.789, 0.22), (0.321, 0.41)]

def to8(cube):
    c = cube.astype(float); return np.round(255*(c - c.min())/(c.max() - c.min())).astype(np.uint8)

def selective(cube, frac, rule, seed=0):
    """Return the plain bands left to the attacker when a fraction `frac` of bands is encrypted by `rule`."""
    B = cube.shape[2]; X = cube.reshape(-1, B).astype(float); n = int(round(frac*B)); g = np.random.default_rng(seed)
    if rule == "variance": order = np.argsort(-X.var(0))
    elif rule == "entropy":
        e = []
        for b in range(B):
            h = np.bincount(cube[:, :, b].ravel().astype(np.int64)); p = h[h > 0]/h.sum(); e.append(-(p*np.log2(p)).sum())
        order = np.argsort(-np.array(e))
    elif rule == "random": order = g.permutation(B)
    elif rule == "block":                                   # one contiguous block of bands, placed at random
        s0 = int(g.integers(0, B - n + 1)); order = np.r_[np.arange(s0, s0 + n), np.setdiff1d(np.arange(B), np.arange(s0, s0 + n))]
    return np.sort(order[n:])

def shared_matrix(cube, seed=11):
    g = np.random.default_rng(seed); H, W, B = cube.shape
    K = g.integers(0, 65536, (H*W, 1)); C = (cube.reshape(-1, B).astype(np.int64) + K) % 65536
    pp = g.permutation(H*W); bp = g.permutation(B); return C[pp][:, bp], pp, bp
