# Fixed points of the 4D-GRM: found by Newton's method from many starts, with the eigenvalues of the Jacobian.
from common import *; from grm import step
def F(u, k, a, c): v = u.copy(); step(v, k, a, c); return v
def J(u, k, a, c):
    u = u.copy(); Q = np.eye(4)
    for i in range(4):
        r, l = (i+1) % 4, (i+3) % 4; d = u[r]-.5; s = k[i]*np.exp(-a*d*d)*(-2*a*d)
        Q[i] = c*Q[i] + s*Q[r] + Q[l]; u[i] = (k[i]*np.exp(-a*d*d) + c*u[i] + u[l]) % 1
    return Q
def fixed_points(k, a, c, starts=20000, seed=0):
    g = np.random.default_rng(seed); found = []
    for u in g.random((starts, 4)):
        for it in range(40):
            r = F(u, k, a, c) - u; r -= np.round(r)       # residual on the torus
            if np.abs(r).max() < 1e-13: break
            try: u = (u - np.linalg.solve(J(u, k, a, c) - np.eye(4), r)) % 1
            except np.linalg.LinAlgError: break
        r = F(u, k, a, c) - u; r -= np.round(r)
        if np.abs(r).max() < 1e-11 and not any(np.abs(((u - f + .5) % 1) - .5).max() < 1e-8 for f in found): found.append(u.copy())
    return np.array(found)
rows = []; lo = 1e9
for nm, k, a, c in (("default", K0, A0, CC0), ("small gains", np.array([2., 3, 4, 5]), 2., 1.2), ("weakest key corner", np.full(4, 10.), 1., 1.5)):
    P = fixed_points(k, a, c, 6000 if nm != "default" else 20000)
    ev = np.array([np.abs(np.linalg.eigvals(J(p, k, a, c))) for p in P]); rho = ev.max(1); lo = min(lo, rho.min())
    print(nm, "fixed points found", len(P), "spectral radius min", rho.min(), "max", rho.max(), "stable", (rho < 1).sum())
    rows.append([nm, f"({', '.join(f'{x:g}' for x in k)})", f"{a:g}", f"{c:g}", len(P), f"{rho.min():.2f}", f"{(ev.min(1)).min():.2e}", int((rho < 1).sum())])
    if nm == "default": np.save("nums/fixed_default.npy", P); setnum(nfix=len(P), rhomin=rho.min())
write_table("t_fixed", "Fixed points of the 4D-GRM found by Newton's method.", "tab:fixed",
            ["Setting", "$(k_1,k_2,k_3,k_4)$", "$a$", "$c$", "Found", r"min $\rho(J)$", r"min $|\mu|$", "Stable"], rows, "lrrrrrrr",
            r"$\rho(J)$ is the largest eigenvalue modulus of the Jacobian at a fixed point and $\mu$ the smallest one. Starts: 20,000 (default) or 6,000 random points.")
