"""Floating-point verification. Needs numpy only; reads data/spaces.npz.

All operators are built literally from the definitions in the note (Kronecker products,
D^2 x D^2 matrices). No code is shared with verify_exact.py, and the optimiser of search.py is not used.

Run:  python verify_numeric.py
"""
import math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(1)
FAIL = []


def check(label, err, tol=1e-8, info=""):
    ok = bool(err <= tol)
    print(f"[{'ok' if ok else 'FAIL'}] {label}: {err:.1e}" + (f"  ({info})" if info else ""), flush=True)
    if not ok:
        FAIL.append(label)


def truth(label, ok, info=""):
    check(label, 0.0 if ok else 1.0, 0.5, info)


hs2 = lambda A: float(np.real(np.vdot(A, A)))
bound = lambda D, M: D * D * M * (M - D + 1) / (D - 1)


def basis(D):
    """same ordering as in search.py: for a<b symmetric, antisymmetric; then diagonal"""
    B = []
    for i in range(D):
        for j in range(i + 1, D):
            m = np.zeros((D, D), complex); m[i, j] = m[j, i] = 1; B.append(m * math.sqrt(D / 2))
            m = np.zeros((D, D), complex); m[i, j] = -1j; m[j, i] = 1j; B.append(m * math.sqrt(D / 2))
    for k in range(1, D):
        B.append(np.diag([1.0] * k + [-k] + [0.0] * (D - k - 1)).astype(complex) * math.sqrt(D / (k * (k + 1))))
    return np.array(B)


def flip(D):
    F = np.zeros((D * D, D * D))
    for a in range(D):
        for b in range(D):
            F[a * D + b, b * D + a] = 1
    return F


def energy(X):
    return sum(hs2(X[i] @ X[j] - X[j] @ X[i]) for i in range(len(X)) for j in range(i))


class V:
    def __init__(s, X):
        s.X = X = np.asarray(X); s.M, s.D = M, D = X.shape[0], X.shape[1]; s.m = M / (D - 1)
        P = (np.eye(D * D) - flip(D)) / 2
        s.Q = sum(x @ x for x in X); s.K = sum(np.kron(x, x) for x in X)
        s.Delta = P @ s.K @ P + s.m * P
        s.A = sum(np.kron(x, x.T) for x in X)                       # Y -> sum X Y X on row-major vec(Y)
        s.Pi = sum(np.outer(x.ravel(), x.ravel().conj()) for x in X) / D
        one = np.eye(D).ravel(); s.J = D * np.outer(one, one)

    def orth(s): return np.abs(np.einsum("aij,bji->ab", s.X, s.X) - s.D * np.eye(s.M)).max()
    def sigma(s): return hs2(s.Q - s.M * np.eye(s.D)) + 2 * hs2(s.Delta)
    def err_b(s): return np.abs(s.A - (s.D * s.Pi - s.m * np.eye(s.D ** 2) + s.m / s.D * s.J)).max()

    def err_srg(s):
        m, I = s.m, np.eye(s.D ** 2)
        return np.abs(s.A @ s.A - (s.M * I + (s.D - 2 + (m - 1) * (m - 2)) * s.A + m * (m - 1) * (s.J - I - s.A))).max()


def random_V(D, M):
    q = np.linalg.qr(rng.standard_normal((D * D - 1, M)))[0]
    return V(np.tensordot(q.T, basis(D), axes=(1, 0)))


def etf_space(vs):
    """Proposition 7: the orthonormal basis X_i = a sum_alpha w_i,alpha P_alpha"""
    vs = np.asarray(vs, complex); N, D = vs.shape; s = (N - D) / (D * (N - 1))
    G = np.abs(vs.conj() @ vs.T) ** 2
    assert np.abs(G - s - (1 - s) * np.eye(N)).max() < 1e-12, "not equiangular"
    P = np.einsum("ai,aj->aij", vs, vs.conj()); w = np.linalg.svd(np.ones((1, N)))[2][1:]
    return math.sqrt(D / (1 - s)) * np.einsum("ia,ajk->ijk", w, P)


def simplex(D):
    U = np.linalg.svd(np.ones((1, D + 1)))[2][1:].T
    return U / np.linalg.norm(U, axis=1, keepdims=True)


def harmonic(S, N):
    return np.exp(2j * np.pi * np.outer(np.arange(N), S) / N) / math.sqrt(len(S))


def paley(q):
    chi = [0] + [1 if any(x * x % q == a for x in range(1, q)) else -1 for a in range(1, q)]
    C = np.ones((q + 1, q + 1)); C[0, 0] = 0
    for i in range(q):
        for j in range(q):
            C[i + 1, j + 1] = chi[(i - j) % q]
    w, U = np.linalg.eigh(C); U = U[:, w > 0]
    return U / np.linalg.norm(U, axis=1, keepdims=True)


def mubs(p):
    w = np.exp(2j * np.pi / p); r = range(p)
    return [np.eye(p)] + [np.array([[w ** ((a * x * x + b * x) % p) for x in r] for b in r]) / math.sqrt(p) for a in r]


def phases(D, z=None):
    X = []
    for a in range(D):
        for b in range(a + 1, D):
            u = np.exp(2j * np.pi * rng.random()) if z is None else z
            m = np.zeros((D, D), complex); m[a, b] = u; m[b, a] = np.conj(u); X.append(m * math.sqrt(D / 2))
    return X


def local(ds):
    D = math.prod(ds); X = []
    for i, d in enumerate(ds):
        for h in basis(d):
            X.append(np.kron(np.kron(np.eye(math.prod(ds[:i])), h), np.eye(math.prod(ds[i + 1:]))))
    return np.array(X), D


def main():
    t0 = time.time(); print(f"numpy {np.__version__}\n")
    print("Theorem 1 and equation (5) on random subspaces (largest relative / absolute error)")
    for D in range(2, 8):
        Ms = range(1, D * D) if D <= 4 else sorted({1, D - 1, D, 2 * D, D * D // 2, D * (D - 1), D * D - 1})
        e1 = e5 = 0
        for M in Ms:
            v = random_V(D, M); S = energy(v.X); e1 = max(e1, abs(S - bound(D, M) - v.sigma()) / max(1, S))
            Y = rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D))
            L = 2 * np.einsum("abcb->ac", (v.Delta @ np.kron(np.eye(D), Y)).reshape(D, D, D, D))
            R = D * (v.Pi @ Y.ravel()).reshape(D, D) - (v.A @ Y.ravel()).reshape(D, D) + v.m * (np.trace(Y) * np.eye(D) - Y)
            e5 = max(e5, np.abs(L - R).max())
        check(f"D={D}, {len(Ms)} values of M: identity (1)", e1); check(f"D={D}: equation (5)", e5)

    print("\nExtremal examples: max of |X_i orthonormality|, sigma, (b), strong regularity")
    ex = {f"simplex ETF, D={D}": etf_space(simplex(D)) for D in range(2, 9)}
    ex.update({f"V_z, random phases, D={D}": phases(D) for D in range(2, 9)})
    for p in (3, 5, 7):
        for q in (2, 3, p + 1):
            ex[f"{q} mutually unbiased bases, D={p}"] = np.concatenate([etf_space(b) for b in mubs(p)[:q]])
    ex["harmonic ETF of 15 vectors in C^7 (M=14)"] = etf_space(harmonic((0, 1, 2, 4, 5, 8, 10), 15))
    ex["Paley ETF of 14 vectors in R^7 (M=13)"] = etf_space(paley(13))
    ex["harmonic ETF of 11 vectors in C^5 (M=10)"] = etf_space(harmonic((1, 3, 4, 5, 9), 11))
    ex["harmonic ETF of 11 vectors in C^6 (M=10)"] = etf_space(harmonic((0, 2, 6, 7, 8, 10), 11))
    for ds in ((2, 2), (3, 3)):
        ex[f"local observables {ds}"] = local(ds)[0]
    for name, X in ex.items():
        v = V(X); e = [v.orth(), abs(v.sigma()), abs(energy(v.X) - bound(v.D, v.M)), v.err_b()]
        if v.M < v.D ** 2 - 1:
            e.append(v.err_srg())
        check(f"{name}, m={v.m:.4g}", max(e))
    d = 5; v = V(np.concatenate([etf_space(b) for b in mubs(d)[:2]]))
    R = np.zeros((d * d, d * d), complex)
    for i in range(d):
        for j in range(d):
            R[i * d + j, i * d + j] -= 2
            if i == j:
                R[i * d + i, i * d + i] += d
            for k in range(d):
                R[(i + k) % d * d + (j + k) % d, i * d + j] += 1
    check("standard + Fourier basis give the quantum rook's graph e_ij -> D delta_ij e_ii - 2e_ij + sum_k e_(i+k,j+k), D=5", np.abs(R - v.A).max())
    inv = []
    for th in (0, math.pi / 8, math.pi / 4, 3 * math.pi / 8, math.pi / 2):
        X = np.array(phases(3, 1)); X[2] = math.sqrt(1.5) * np.array([[0, 0, 0], [0, 0, np.exp(1j * th)], [0, np.exp(-1j * th), 0]])
        inv.append(sum(np.real(np.trace(a @ b @ c)) ** 2 for a in X for b in X for c in X))
    truth("D=3: a unitary invariant separates members of V_z (continuous moduli)", min(abs(a - b) for i, a in enumerate(inv) for b in inv[:i]) > 1, ", ".join(f"{x:.3f}" for x in inv))

    print("\nProposition 9 and Remark 10")
    for ds in ((2, 3), (2, 4), (2, 5), (3, 4), (2, 2, 2)):
        X, D = local(ds); v = V(X); s = v.sigma()
        if len(ds) == 2:
            a, b = ds; check(f"{ds}: defect formula", abs(s - D * (a - b) ** 2 * (a * a - 1) * (b * b - 1) / (D - 1)), 1e-7, f"sigma={s:.6f}")
        want = sorted(v.M - sum(d * d for i, d in enumerate(ds) if T >> i & 1) for T in range(2 ** len(ds))
                      for _ in range(math.prod(d * d - 1 for i, d in enumerate(ds) if T >> i & 1)))
        check(f"{ds}: spectrum of A_V", np.abs(np.linalg.eigvalsh(v.A) - want).max())

    print("\nProposition 12 and Corollary 13, random commuting Z in a random basis")
    ei = el = 0; worst = np.inf
    for D in range(3, 7):
        for k in range(1, D):
            for _ in range(5):
                M = int(rng.integers(1, D * D - 1)); v = random_V(D, M)
                U = np.linalg.qr(rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D)))[0]
                o = np.linalg.qr(np.column_stack([np.ones(D), rng.standard_normal((D, D - 1))]))[0][:, 1:k + 1].T * math.sqrt(D)
                z = V([U @ np.diag(r) @ U.conj().T for r in o])
                T = sum(hs2(x @ y - y @ x) for x in v.X for y in z.X); p = sum(np.real(np.trace(x @ y)) ** 2 for x in v.X for y in z.X) / D ** 2
                L = T - 2 * D * D / (D - 1) * (k * M - (D - 1) * p)
                R = 2 * np.real(np.trace((v.Q - M * np.eye(D)) @ (z.Q - k * np.eye(D)))) + 4 * np.real(np.trace(v.Delta @ z.Delta))
                ei = max(ei, abs(L - R)); worst = min(worst, 4 * D * D / (D - 1) * k * (D - 1 - k) * v.sigma() - L * L)
    check("identity in the proof", ei); check("inequality (largest violation)", max(0, -worst))
    w = np.inf
    for D, k in ((4, 1), (5, 1), (5, 2), (6, 2)):
        d = D - k; B = basis(d) * math.sqrt(D / d)                # V inside su(d), commuting with and orthogonal to Z
        for M in range(1, d * d):
            q = np.linalg.qr(rng.standard_normal((d * d - 1, M)))[0]; X = np.zeros((M, D, D), complex); X[:, :d, :d] = np.tensordot(q.T, B, axes=(1, 0))
            w = min(w, energy(X) - D * D / (D - 1 - k) * M * (M - D + 1 + k))
    check("Corollary 13 (largest violation)", max(0, -w))

    print("\nStored spaces from search.py (data/spaces.npz): everything recomputed from the definitions")
    Z = np.load(os.path.join(HERE, "data", "spaces.npz"), allow_pickle=False)
    get = lambda n, D: V(np.tensordot(Z[n].T, basis(D), axes=(1, 0)))
    table = {(5, 6): 0.051495, (6, 7): 0.035714, (7, 8): 0.028133, (7, 9): 0.019944, (7, 10): 0.002671}
    for (D, M), val in table.items():
        v = get(f"best_D{D}_M{M}", D); s = (energy(v.X) - bound(D, M)) / D ** 2; B = basis(D); g = 0
        for i in range(M):                                          # stationarity: derivative towards V_perp
            G = 4 * sum(x @ (x @ v.X[i] - v.X[i] @ x) - (x @ v.X[i] - v.X[i] @ x) @ x for x in v.X) / D ** 2
            c = np.real(np.einsum("pij,ji->p", B, G)); g = max(g, np.abs(c - Z[f"best_D{D}_M{M}"] @ (Z[f"best_D{D}_M{M}"].T @ c)).max())
        check(f"({D},{M}): sigma/D^2 = {s:.6f}, table value {val}", max(abs(s - val) - 5e-7, 0) + v.orth(), info=f"gradient {g:.0e}")
    worst = 0; skip = []
    for n in Z.files:
        if n.startswith("scan_"):
            D, M = (int(x[1:]) for x in n.split("_")[1:]); v = get(n, D)
            if (D, M) in table or (D, M) in ((7, 13), (7, 14)):
                skip.append((D, M)); continue
            worst = max(worst, abs(energy(v.X) - bound(D, M)) / D ** 2)
    check(f"all other (D,M) with D <= 7: largest sigma/D^2", worst, 1e-11, "(7,13) and (7,14) are covered by the exact ETFs above")
    v = get("srg_nonextremal_D4_M4", 4); ev, U = np.linalg.eigh(v.A); E = U[:, np.abs(ev - (4 - v.m)) < 1e-6]; E = E @ E.conj().T
    s = energy(v.X); check("Question 15, D=M=4: strongly regular equation", max(v.err_srg(), v.orth()), info=f"S/D^2 = {s / 16:.9f}, bound 4/3")
    check("   Proposition 5 for this space", abs(s - bound(4, 4) - 16 * (4 - np.real(np.trace(v.Pi @ E)))), info=f"rank E = {round(np.trace(E).real)}, Tr(Pi_V E) = {np.real(np.trace(v.Pi @ E)):.6f}")

    print(f"\n{'ALL CHECKS PASSED' if not FAIL else 'FAILED: ' + '; '.join(FAIL)}   [{time.time() - t0:.0f} s]")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
