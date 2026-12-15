"""Numerical searches behind Section 6 (Questions 14 and 15). Writes the files in data/.

Minimises sigma(V)/D^2 over M-dimensional spaces V of traceless Hermitian D x D matrices
(L-BFGS with the analytic gradient, random starts). Coordinates are with respect to basis(D) below.
The run counts depend slightly on library versions; the minima do not.

Run:  python search.py          (a few minutes on a desktop computer)
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "1"
import csv, json, math, platform, time
from multiprocessing import Pool
import numpy as np
import scipy
from scipy.optimize import least_squares, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
TABLE = [(5, 6, 400), (6, 7, 400), (7, 8, 400), (7, 9, 400), (7, 10, 800), (7, 14, 400)]


def basis(D):
    """orthogonal basis of the traceless Hermitian D x D matrices with Tr(B_a B_b) = D delta_ab.
    Order: for a<b the pair (symmetric, antisymmetric), then D-1 diagonal matrices."""
    B = []
    for i in range(D):
        for j in range(i + 1, D):
            m = np.zeros((D, D), complex); m[i, j] = m[j, i] = math.sqrt(D / 2); B.append(m)
            m = np.zeros((D, D), complex); m[i, j] = -1j * math.sqrt(D / 2); m[j, i] = 1j * math.sqrt(D / 2); B.append(m)
    for k in range(1, D):
        d = np.zeros(D); d[:k] = 1; d[k] = -k
        B.append(np.diag(d * math.sqrt(D / (k * (k + 1)))).astype(complex))
    return np.array(B)


def problem(D, M):
    B = basis(D); n = len(B); Bf = B.reshape(n, -1); bound = M * (M - D + 1) / (D - 1)

    def fg(y):
        U, s, Vt = np.linalg.svd(y.reshape(n, M), full_matrices=False)      # columns -> orthonormal frame U Vt
        X = ((U @ Vt).T @ Bf).reshape(M, D, D)
        Q = np.einsum("aij,ajk->ik", X, X)
        T = (X.reshape(M, -1).T @ X.reshape(M, -1)).reshape(D, D, D, D)
        E = np.einsum("ijkl,ajk->ail", T, X, optimize=True)                  # sum_b X_b X_a X_b
        S = float(np.real(np.trace(Q @ Q) - np.einsum("aij,aji->", X, E)))
        G = 2 * (Q @ X + X @ Q) - 4 * E
        g = np.real(G.reshape(M, -1).conj() @ Bf.T).T
        A = U.T @ g @ Vt.T
        grad = ((g @ Vt.T - U @ A) / s[None, :]) @ Vt + U @ ((A - A.T) / (s[:, None] + s[None, :])) @ Vt
        return S / D ** 2 - bound, grad.ravel() / D ** 2
    return n, fg


def frame(y, n, M):
    U, _, Vt = np.linalg.svd(y.reshape(n, M), full_matrices=False)
    return U @ Vt


OPT = dict(maxiter=6000, maxfun=8000, ftol=1e-16, gtol=1e-10)


def chunk(a):
    """ten runs with one seed"""
    D, M, seed = a
    n, fg = problem(D, M); rng = np.random.default_rng(seed); out = []
    for _ in range(10):
        r = minimize(fg, rng.standard_normal(n * M), jac=True, method="L-BFGS-B", options=OPT)
        out.append((float(r.fun), frame(r.x, n, M)))
    return out


def first_zero(a):
    D, M = a
    n, fg = problem(D, M); rng = np.random.default_rng(1000 * D + M); best = None
    for t in range(1, 41):
        r = minimize(fg, rng.standard_normal(n * M), jac=True, method="L-BFGS-B", options=OPT)
        if best is None or r.fun < best[0]:
            best = (float(r.fun), frame(r.x, n, M))
        if best[0] < 1e-11:
            break
    return D, M, best[0], t, best[1]


def srg_run(a):
    """least-squares search for strongly regular spaces with parameters (4)"""
    D, M, seed = a
    B = basis(D); n = len(B); m = M / (D - 1); lam, mu = D - 2 + (m - 1) * (m - 2), m * (m - 1)
    one = np.eye(D).ravel(); J = D * np.outer(one, one); I = np.eye(D * D)

    def X_of(y): return np.tensordot(frame(y, n, M).T, B, axes=(1, 0))

    def res(y):
        A = sum(np.kron(x, x.T) for x in X_of(y)); E = A @ A - (M * I + lam * A + mu * (J - I - A))
        return np.concatenate([E.real.ravel(), E.imag.ravel()])
    r = least_squares(res, np.random.default_rng(seed).standard_normal(n * M), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=400)
    X = X_of(r.x)
    S = 0.5 * sum(np.linalg.norm(x @ y - y @ x) ** 2 for x in X for y in X)
    return D, M, seed, float(np.abs(r.fun).max()), float(S / D ** 2), frame(r.x, n, M)


def main():
    t0 = time.time(); os.makedirs(DATA, exist_ok=True); arrays = {}; summary = []; runs = []
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as p:
        print("Question 14: all D <= 7, D-1 <= M <= (D^2-1)/2")
        jobs = [(D, M) for D in range(2, 8) for M in range(D - 1, (D * D - 1) // 2 + 1)]
        for D, M, f, t, C in sorted(p.imap_unordered(first_zero, jobs), key=lambda r: r[:2]):
            arrays[f"scan_D{D}_M{M}"] = C
            summary.append(dict(D=D, M=M, sigma_over_D2=f, runs=t)); print(f"  ({D},{M}): {f:.3e} after {t} run(s)")
        print("table of Question 14 and the case (7,14)")
        for D, M, tot in TABLE:
            res = sum(p.map(chunk, [(D, M, 7000 + 100 * D + M + 10000 * s) for s in range(tot // 10)], chunksize=1), [])
            f = np.array([r[0] for r in res]); i = int(np.argmin(f)); arrays[f"best_D{D}_M{M}"] = res[i][1]
            runs += [dict(D=D, M=M, run=k, sigma_over_D2=repr(float(v))) for k, v in enumerate(f)]
            print(f"  ({D},{M}): best {f[i]:.9f}, reached (within 1e-7) by {(f < f[i] + 1e-7).sum()}/{tot} runs")
        print("Question 15: least-squares search")
        q15 = []
        for D, M, tot in ((4, 4, 60), (3, 3, 60), (3, 4, 60), (3, 5, 60)):
            R = [r for r in p.map(srg_run, [(D, M, 100 * D + M + 1000 * s) for s in range(tot)]) if r[3] < 1e-10]
            vals = {}
            for r in R:
                vals[round(r[4], 6)] = vals.get(round(r[4], 6), 0) + 1
            b = M * (M - D + 1) / (D - 1)
            q15.append(dict(D=D, M=M, runs=tot, solutions=len(R), S_over_D2={str(k): v for k, v in sorted(vals.items())}, bound=b)); print("  ", q15[-1])
            if D == 4:
                r = max(R, key=lambda r: r[4]); arrays["srg_nonextremal_D4_M4"] = r[5]
    np.savez_compressed(os.path.join(DATA, "spaces.npz"), **arrays)
    for name, rows in (("scan_D_le_7.csv", summary), ("table_runs.csv", runs)):
        with open(os.path.join(DATA, name), "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    with open(os.path.join(DATA, "question15.json"), "w") as f:
        json.dump(q15, f, indent=1)
    print(f"python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
