# GRM-HSI: spectrum-first encryption of 16-bit hyperspectral cubes with the 4D-GRM keystream.
# Key 256 bits, nonce 128 bits. The cube (H x W x B) is seen as N = H*W pixels by B bands.
# Pass 1: chain along each pixel's spectrum with a fresh keystream word for every pixel and band.
# Pass 2: chain over the pixels inside each band.   Pass 3: spectrum again, backwards.   Pass 4: pixels again, backwards.
# Every pass is  y = (x * o + h(prev) [+ k]) mod 2^16  with odd o and the keyed bijection h(v) = rotl16(((v xor s) m) mod 2^16, r).
import hashlib, numpy as np
from numba import njit, prange
from grm import stream16

M16 = 0xFFFF

def inv16(o):
    return pow(int(o), -1, 1 << 16)

def schedule(key, nonce, shape):
    """Map parameters, start point and the small constants of the four passes, all from SHAKE-256."""
    H, W, B = shape
    d = hashlib.shake_256(b"GRM-HSI v1" + key + nonce + np.array([H, W, B], np.uint32).tobytes()).digest(96)
    f = np.frombuffer(d[:72], np.uint64).astype(np.float64) / 2.0**64          # 9 numbers in [0,1)
    k = 10 + 90*f[:4]; a = 1 + 9*f[4]; c = 1.5 + 3.5*f[5]
    u0 = np.array([f[6], f[7], f[8], (f[6] + f[7] + f[8]) % 1.0]); u0 = np.clip(u0, 1e-6, 1 - 1e-6)
    w = np.frombuffer(d[72:96], np.uint16).astype(np.int64)                   # 12 words
    o = np.array([w[i] | 1 for i in range(4)], np.int64)                      # odd multipliers
    m = np.array([w[4+i] | 1 for i in range(4)], np.int64)                    # odd multipliers inside h
    s = np.array([w[8+i] for i in range(4)], np.int64)                        # xor masks inside h
    r = np.array([1 + (int(w[i]) >> 8) % 15 for i in range(4)], np.int64)     # rotations 1..15
    return k, a, c, u0, o, m, s, r

@njit(cache=True, inline="always")
def h(v, s, m, r):
    t = ((v ^ s) * m) & 0xFFFF
    return ((t << r) | (t >> (16 - r))) & 0xFFFF

@njit(cache=True, parallel=True)
def _spec_fwd(X, K, iv, o, s, m, r, inverse):
    N, B = X.shape
    for n in prange(N):
        prev = iv[n]
        for b in range(B):
            if not inverse:
                y = ((X[n, b] + K[n, b]) * o + h(prev, s, m, r)) & 0xFFFF; X[n, b] = y; prev = y
            else:
                y = X[n, b]; X[n, b] = (((y - h(prev, s, m, r)) * o) - K[n, b]) & 0xFFFF; prev = y

@njit(cache=True, parallel=True)
def _spec_bwd(X, iv, o, s, m, r, inverse):
    N, B = X.shape
    for n in prange(N):
        prev = iv[n]
        for b in range(B - 1, -1, -1):
            if not inverse:
                y = (X[n, b] * o + h(prev, s, m, r)) & 0xFFFF; X[n, b] = y; prev = y
            else:
                y = X[n, b]; X[n, b] = ((y - h(prev, s, m, r)) * o) & 0xFFFF; prev = y

@njit(cache=True, parallel=True)
def _pix(X, iv, o, s, m, r, backward, inverse):
    N, B = X.shape
    for b in prange(B):
        prev = iv[b]
        for q in range(N):
            n = N - 1 - q if backward else q
            if not inverse:
                y = (X[n, b] * o + h(prev, s, m, r)) & 0xFFFF; X[n, b] = y; prev = y
            else:
                y = X[n, b]; X[n, b] = ((y - h(prev, s, m, r)) * o) & 0xFFFF; prev = y

def _streams(key, nonce, shape):
    H, W, B = shape; N = H*W
    k, a, c, u0, o, m, s, r = schedule(key, nonce, shape)
    Z = stream16(k, a, c, u0, N*B + 2*N + 2*B, 1000).astype(np.int64)
    K1 = Z[:N*B].reshape(N, B); p = N*B
    ivs = (Z[p:p+N], Z[p+N:p+N+B], Z[p+N+B:p+2*N+B], Z[p+2*N+B:p+2*N+2*B])
    return K1, ivs, o, m, s, r

def encrypt(cube, key, nonce):
    shape = cube.shape; H, W, B = shape
    K1, iv, o, m, s, r = _streams(key, nonce, shape)
    X = cube.reshape(H*W, B).astype(np.int64)
    _spec_fwd(X, K1, iv[0], o[0], s[0], m[0], r[0], False)
    _pix(X, iv[1], o[1], s[1], m[1], r[1], False, False)
    _spec_bwd(X, iv[2], o[2], s[2], m[2], r[2], False)
    _pix(X, iv[3], o[3], s[3], m[3], r[3], True, False)
    return X.astype(np.uint16).reshape(shape)

def decrypt(ciph, key, nonce):
    shape = ciph.shape; H, W, B = shape
    K1, iv, o, m, s, r = _streams(key, nonce, shape)
    oi = [inv16(x) for x in o]
    X = ciph.reshape(H*W, B).astype(np.int64)
    _pix(X, iv[3], oi[3], s[3], m[3], r[3], True, True)
    _spec_bwd(X, iv[2], oi[2], s[2], m[2], r[2], True)
    _pix(X, iv[1], oi[1], s[1], m[1], r[1], False, True)
    _spec_fwd(X, K1, iv[0], oi[0], s[0], m[0], r[0], True)
    return X.astype(np.uint16).reshape(shape)
