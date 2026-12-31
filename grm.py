# The 4D Gauss ring map (4D-GRM) on [0,1)^4, its orbits, Lyapunov exponents and keystream.
#   u1' = {k1 g(u2)  + c u1 + u4 }
#   u2' = {k2 g(u3)  + c u2 + u1'}
#   u3' = {k3 g(u4)  + c u3 + u2'}
#   u4' = {k4 g(u1') + c u4 + u3'}      g(u) = exp(-a (u - 1/2)^2),  {.} = fractional part
# g is evaluated with a portable exp (pexp) so that every platform gives the same keystream.
# Each line is a shear with Jacobian determinant c, so |det J| = c^4 and the exponents sum to 4 ln c.
import numpy as np
from numba import njit, prange

@njit(cache=True, fastmath=False)
def pexp(x):
    """Portable exp for x in [-3, 0]: Taylor series of exp(x/16) (degree 12, Horner) squared four times.
    It uses only + and *, which IEEE 754 rounds the same way on every platform, so the keystream does not
    depend on the exp function of a particular maths library (those differ in the last bit)."""
    y = x*0.0625; p = 1.0
    for n in range(12, 0, -1):
        p = 1.0 + y*p/n
    p = p*p; p = p*p; p = p*p; p = p*p
    return p

@njit(cache=True, fastmath=False)
def g(u, a):
    d = u - 0.5
    return pexp(-a*d*d)

@njit(cache=True)
def step(u, k, a, c):
    u[0] = (k[0]*g(u[1], a) + c*u[0] + u[3]) % 1.0
    u[1] = (k[1]*g(u[2], a) + c*u[1] + u[0]) % 1.0
    u[2] = (k[2]*g(u[3], a) + c*u[2] + u[1]) % 1.0
    u[3] = (k[3]*g(u[0], a) + c*u[3] + u[2]) % 1.0

@njit(cache=True)
def orbit(k, a, c, u0, n, skip):
    u = u0.copy(); out = np.empty((n, 4))
    for t in range(skip): step(u, k, a, c)
    for t in range(n):
        step(u, k, a, c); out[t] = u
    return out

@njit(cache=True)
def _tan(u, Q, k, a, c):
    # one step of the map together with its tangent vectors (columns of Q)
    for i in range(4):
        r = (i + 1) % 4; l = (i + 3) % 4
        d = u[r] - 0.5; e = pexp(-a*d*d); s = k[i]*e*(-2.0*a*d)
        new = (k[i]*e + c*u[i] + u[l]) % 1.0
        for j in range(4):
            Q[i, j] = c*Q[i, j] + s*Q[r, j] + Q[l, j]
        u[i] = new

@njit(cache=True)
def les(k, a, c, u0, n, skip):
    u = u0.copy(); Q = np.eye(4); S = np.zeros(4)
    for t in range(skip): step(u, k, a, c)
    for t in range(n):
        _tan(u, Q, k, a, c)
        # modified Gram-Schmidt on the columns
        for j in range(4):
            for m in range(j):
                p = 0.0
                for i in range(4): p += Q[i, j]*Q[i, m]
                for i in range(4): Q[i, j] -= p*Q[i, m]
            nr = 0.0
            for i in range(4): nr += Q[i, j]*Q[i, j]
            nr = np.sqrt(nr); S[j] += np.log(nr)
            for i in range(4): Q[i, j] /= nr
    return S/n

@njit(cache=True, parallel=True)
def les_many(K, A, C, U, n, skip):
    m = K.shape[0]; out = np.empty((m, 4))
    for q in prange(m):
        e = les(K[q], A[q], C[q], U[q], n, skip)
        out[q] = -np.sort(-e)
    return out

@njit(cache=True)
def stream16(k, a, c, u0, nwords, warm):
    """16-bit words: each step gives 8 words, bits 16..47 of every variable's fraction (two words each)."""
    u = u0.copy(); out = np.empty(nwords, np.uint16)
    for t in range(warm): step(u, k, a, c)
    i = 0
    while i < nwords:
        step(u, k, a, c)
        for j in range(4):
            z = np.uint64(u[j]*281474976710656.0)          # u * 2^48
            w = (z >> np.uint64(16)) & np.uint64(0xFFFFFFFF)
            if i < nwords: out[i] = np.uint16(w & np.uint64(0xFFFF)); i += 1
            if i < nwords: out[i] = np.uint16(w >> np.uint64(16)); i += 1
    return out
