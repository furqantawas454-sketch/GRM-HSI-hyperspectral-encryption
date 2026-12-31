# Quick check: exact round trip on every scene, and the exponent sum of the map.
from common import *; from cipher import encrypt, decrypt; from grm import les; import time
E = les(K0, A0, CC0, U0, 20000, 1000); print("exponents at the default point", E, "sum", E.sum(), "4 ln c", 4*np.log(CC0))
setnum(l1=E[0], l2=E[1], l3=E[2], l4=E[3], lsum=E.sum())
for nm in SCENES:
    P, gt = load_scene(nm); C = encrypt(P, KEY, NONCE); ok = bool((decrypt(C, KEY, NONCE) == P).all())
    print(nm, P.shape, "exact round trip:", ok); assert ok
