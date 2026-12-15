"""Exact verification in rational arithmetic. Standard library only, no rounding anywhere.

A subspace V is given by ANY basis Y_1..Y_M with entries in Q(i). With the Gram matrix
g_ab = Tr(Y_a Y_b), every quantity of the note is rational in the Y_a, for example
    K = sum_i X_i (x) X_i = D * sum_ab (g^-1)_ab Y_a (x) Y_b ,
because X_i is an orthonormal basis of V with Tr(X_i X_j) = D delta_ij.
So square roots never appear and "==" below means exact equality.

Run:  python verify_exact.py
"""
import itertools, math, random, sys, time
from fractions import Fraction as Fr

random.seed(20261215)
FAIL = []


def check(label, ok, info=""):
    print(f"[{'ok' if ok else 'FAIL'}] {label}" + (f"  ({info})" if info else ""), flush=True)
    if not ok:
        FAIL.append(label)


# ---------- matrices over Q(i): dict {(row, col): (re, im)}, zero entries omitted ----------
class Mat:
    __slots__ = ("n", "d")

    def __init__(self, n, d=None):
        self.n = n
        self.d = {k: v for k, v in (d or {}).items() if v[0] or v[1]}

    def __add__(self, o):
        d = dict(self.d)
        for k, (a, b) in o.d.items():
            x = d.get(k, (0, 0))
            d[k] = (x[0] + a, x[1] + b)
        return Mat(self.n, d)

    def scale(self, c):
        return Mat(self.n, {k: (c * a, c * b) for k, (a, b) in self.d.items()})

    def __sub__(self, o):
        return self + o.scale(Fr(-1))

    def __matmul__(self, o):
        rows = {}
        for (j, k), v in o.d.items():
            rows.setdefault(j, []).append((k, v))
        d = {}
        for (i, j), (a, b) in self.d.items():
            for k, (c, e) in rows.get(j, ()):
                x = d.get((i, k), (0, 0))
                d[i, k] = (x[0] + a * c - b * e, x[1] + a * e + b * c)
        return Mat(self.n, d)

    def kron(self, o):
        n = o.n
        return Mat(self.n * n, {(i * n + k, j * n + l): (a * c - b * e, a * e + b * c)
                                for (i, j), (a, b) in self.d.items() for (k, l), (c, e) in o.d.items()})

    def tr(self):
        return (sum((v[0] for (i, j), v in self.d.items() if i == j), Fr(0)),
                sum((v[1] for (i, j), v in self.d.items() if i == j), Fr(0)))

    def norm2(self):
        return sum((a * a + b * b for a, b in self.d.values()), Fr(0))

    def zero(self):
        return not self.d


def eye(n):
    return Mat(n, {(i, i): (Fr(1), Fr(0)) for i in range(n)})


def flip(D):
    return Mat(D * D, {(a * D + b, b * D + a): (Fr(1), Fr(0)) for a in range(D) for b in range(D)})


def unit(D, a, b):
    return Mat(D, {(a, b): (Fr(1), Fr(0))})


def tr2(A, D):
    """partial trace over the second factor"""
    d = {}
    for (r, c), (a, b) in A.d.items():
        if r % D == c % D:
            k = (r // D, c // D)
            x = d.get(k, (0, 0))
            d[k] = (x[0] + a, x[1] + b)
    return Mat(D, d)


def inner(A, B):
    """Tr(A* B), real part"""
    return sum((a * B.d[k][0] + b * B.d[k][1] for k, (a, b) in A.d.items() if k in B.d), Fr(0))


def inverse(g):
    n = len(g)
    m = [list(map(Fr, r)) + [Fr(i == j) for j in range(n)] for i, r in enumerate(g)]
    for c in range(n):
        p = next((r for r in range(c, n) if m[r][c]), None)
        if p is None:
            return None
        m[c], m[p] = m[p], m[c]
        m[c] = [x / m[c][c] for x in m[c]]
        for r in range(n):
            if r != c and m[r][c]:
                f = m[r][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [r[n:] for r in m]


# ---------- the objects of the note ----------
class Space:
    def __init__(self, Y, D):
        self.Y, self.D, self.M = Y, D, len(Y)
        self.m = Fr(self.M, D - 1)
        self.gi = inverse([[inner(a, b) for b in Y] for a in Y])
        assert self.gi is not None, "basis is linearly dependent"
        # dual basis: sum_i X_i f(X_i) = D * sum_a Y_a f(Yd_a) for bilinear expressions
        self.Yd = []
        for a in range(self.M):
            S = Mat(D)
            for b in range(self.M):
                if self.gi[a][b]:
                    S = S + Y[b].scale(self.gi[a][b])
            self.Yd.append(S)
        self.K = Mat(D * D)
        self.Q = Mat(D)
        for y, z in zip(Y, self.Yd):
            self.K = self.K + y.kron(z).scale(Fr(D))
            self.Q = self.Q + (y @ z).scale(Fr(D))
        self.F = flip(D)
        self.P = (eye(D * D) - self.F).scale(Fr(1, 2))
        self.Delta = self.P @ self.K @ self.P + self.P.scale(self.m)

    def S(self):
        """directly from commutators: sum_{i<j} ||[X_i,X_j]||^2"""
        t = Fr(0)
        for a in range(self.M):
            for b in range(self.M):
                t += inner(self.Y[a] @ self.Y[b] - self.Y[b] @ self.Y[a],
                           self.Yd[a] @ self.Yd[b] - self.Yd[b] @ self.Yd[a])
        return t * self.D ** 2 / 2

    def bound(self):
        D, M = self.D, self.M
        return Fr(D * D * M * (M - D + 1), D - 1)

    def A(self, Z):
        R = Mat(self.D)
        for y, z in zip(self.Y, self.Yd):
            R = R + (y @ Z @ z).scale(Fr(self.D))
        return R

    def Pi(self, Z):
        R = Mat(self.D)
        for y, z in zip(self.Y, self.Yd):
            a, b = (z @ Z).tr()
            R = R + Mat(self.D, {k: (a * u - b * v, a * v + b * u) for k, (u, v) in y.d.items()})
        return R


def herm_basis(D):
    """integer basis of the traceless Hermitian matrices"""
    B = []
    for a in range(D):
        for b in range(a + 1, D):
            B.append(Mat(D, {(a, b): (Fr(1), Fr(0)), (b, a): (Fr(1), Fr(0))}))
            B.append(Mat(D, {(a, b): (Fr(0), Fr(-1)), (b, a): (Fr(0), Fr(1))}))
    for k in range(1, D):
        B.append(Mat(D, {**{(i, i): (Fr(1), Fr(0)) for i in range(k)}, (k, k): (Fr(-k), Fr(0))}))
    return B


def comb(c, B):
    R = Mat(B[0].n)
    for x, b in zip(c, B):
        if x:
            R = R + b.scale(Fr(x))
    return R


def random_space(D, M):
    B = herm_basis(D)
    while True:
        Y = [comb([random.randint(-2, 2) for _ in B], B) for _ in range(M)]
        if M == 0 or inverse([[inner(a, b) for b in Y] for a in Y]) is not None:
            return Y


def complement(Y, D):
    """rational basis of the orthogonal complement among traceless Hermitian matrices"""
    B = herm_basis(D)
    rows = [[inner(y, b) for b in B] for y in Y]
    n, piv, r = len(B), [], 0
    for c in range(n):
        p = next((i for i in range(r, len(rows)) if rows[i][c]), None)
        if p is None:
            continue
        rows[r], rows[p] = rows[p], rows[r]
        rows[r] = [x / rows[r][c] for x in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c]:
                f = rows[i][c]
                rows[i] = [x - f * y for x, y in zip(rows[i], rows[r])]
        piv.append(c)
        r += 1
    out = []
    for c in (c for c in range(n) if c not in piv):
        v = [Fr(0)] * n
        v[c] = Fr(1)
        for i, q in enumerate(piv):
            v[q] = -rows[i][c]
        out.append(comb(v, B))
    return out


def eq5(V):
    """equation (5) on all matrix units Y"""
    D = V.D
    for a in range(D):
        for b in range(D):
            Z = unit(D, a, b)
            L = tr2(V.Delta @ eye(D).kron(Z), D).scale(Fr(2))
            R = V.Pi(Z).scale(Fr(D)) - V.A(Z) + (eye(D).scale(Z.tr()[0]) - Z).scale(V.m)
            if not (L - R).zero():
                return False
    return True


def graph_b(V):
    """Theorem 4(b) and the strong regularity equation with parameters (4), on all matrix units"""
    D, M, m = V.D, V.M, V.m
    lam, mu = D - 2 + (m - 1) * (m - 2), m * (m - 1)
    okb = okr = True
    for a in range(D):
        for b in range(D):
            Z = unit(D, a, b)
            J = eye(D).scale(D * Z.tr()[0])
            AZ = V.A(Z)
            okb &= (AZ - (V.Pi(Z).scale(Fr(D)) - Z.scale(m) + J.scale(m / D))).zero()
            okr &= (V.A(AZ) - (Z.scale(Fr(M)) + AZ.scale(lam) + (J - Z - AZ).scale(mu))).zero()
    return okb, okr


def local(ds):
    D, Y = math.prod(ds), []
    for i, d in enumerate(ds):
        for h in herm_basis(d):
            Y.append(eye(math.prod(ds[:i])).kron(h).kron(eye(math.prod(ds[i + 1:]))))
    return Y, D


def phases(D):
    z = [(Fr(1), Fr(0)), (Fr(0), Fr(1)), (Fr(3, 5), Fr(4, 5)), (Fr(5, 13), Fr(-12, 13)), (Fr(-8, 17), Fr(15, 17))]
    Y = []
    for a in range(D):
        for b in range(a + 1, D):
            x, y = random.choice(z)
            Y.append(Mat(D, {(a, b): (x, y), (b, a): (x, -y)}))
    return Y


def tetrahedron():
    vs = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    P = [Mat(3, {(i, j): (Fr(v[i] * v[j], 3), Fr(0)) for i in range(3) for j in range(3)}) for v in vs]
    return [P[i] - P[3] for i in range(3)]


def main():
    t0 = time.time()
    print("Python", sys.version.split()[0], "- exact rational arithmetic\n")
    print("Section 2. Theorem 1, Lemma 2, Corollary 3, equation (5)")
    for D, Ms in ((2, (1, 2, 3)), (3, range(1, 9)), (4, (1, 3, 5, 8, 12, 15))):
        o1 = o3 = o2 = oc = o5 = True
        for M in Ms:
            Y = random_space(D, M)
            V = Space(Y, D)
            S = V.S()
            R = V.Q - eye(D).scale(Fr(M))
            o1 &= S == V.bound() + R.norm2() + 2 * V.Delta.norm2()
            o3 &= (tr2(V.Delta, D) + R.scale(Fr(1, 2))).zero() and V.Delta.tr() == (0, 0)
            W = Space(complement(Y, D), D)
            o2 &= W.M == D * D - 1 - M and (W.Delta + V.Delta).zero()
            oc &= W.S() - W.bound() == S - V.bound()
            o5 &= eq5(V)
        n = len(list(Ms))
        check(f"identity (1), D={D}, {n} random subspaces", o1)
        check(f"equation (3) and Tr Delta = 0, D={D}", o3)
        check(f"Lemma 2(ii): Delta(V_perp) = -Delta(V), D={D}", o2)
        check(f"Corollary 3: sigma(V_perp) = sigma(V), D={D}", oc)
        check(f"equation (5) on all matrix units, D={D}", o5)
    for D in (2, 3, 4):
        ok = True
        for r in range(0, D):
            diag = herm_basis(D)[D * (D - 1):]
            V = Space(complement(diag[:r], D) if r else herm_basis(D), D)
            M = D * D - 1 - r
            ok &= V.S() == Fr(D * D, D - 1) * (M * (M - D + 1) + r * (D - 1 - r))
        check(f"Corollary 3: minimum formula with commutative V_perp, D={D}, all r <= D-1", ok)

    print("\nSection 3. Parameters (4), Theorem 4")
    ok = True
    for D in range(2, 41):
        for M in range(1, D * D - 1):
            m = Fr(M, D - 1)
            k, lam, mu, th, ta = m * (D - 1), D - 2 + (m - 1) * (m - 2), m * (m - 1), D - m, -m
            ok &= k == M and th + ta == lam - mu and th * ta == mu - k and k * k == k * (1 + lam - mu) + mu * (D * D - 1)
    check("parameter identities behind (4), all 2 <= D <= 40 and 0 < M < D^2-1", ok)
    ex = [("tetrahedron ETF, D=3", tetrahedron(), 3)] + [(f"V_z with rational phases, D={D}", phases(D), D) for D in (2, 3, 4, 5)] + [("local observables 2x2", *local((2, 2)))]
    for name, Y, D in ex:
        V = Space(Y, D)
        b, r = graph_b(V)
        check(f"{name}: Delta = 0, S = bound, (b), strong regularity", V.Delta.zero() and V.S() == V.bound() and b and r, f"M={V.M}, S={V.S()}")
    Y = random_space(3, 4)
    V = Space(Y, 3)
    check("a random subspace (D=3, M=4) is not extremal and (b) fails", not V.Delta.zero() and not graph_b(V)[0])
    T = Space(tetrahedron(), 3)
    U = Space([Mat(3, {(a, b): (Fr(1), Fr(0)), (b, a): (Fr(1), Fr(0))}) for a, b in ((0, 1), (0, 2), (1, 2))], 3)
    check("V_z with z=1, D=3, equals the tetrahedron ETF space", all((T.Pi(y) - y).zero() for y in U.Y))

    print("\nExample 6. Two-qubit Pauli matrices")
    lab = [(a, b) for a in range(4) for b in range(4)][1:]
    sgn = [[1 if sum(bool(x and y and x != y) for x, y in zip(p, q)) % 2 == 0 else -1 for q in lab] for p in lab]
    cnt = {}
    for c in itertools.combinations(range(15), 6):
        ev = [sum(sgn[p][i] for i in c) for p in range(15)]        # eigenvalues of A_V on the Paulis
        if all(e in (2, -2) for e in ev):
            t = sum(ev[i] == 2 for i in c)                          # Tr(Pi_V E)
            cnt[t] = cnt.get(t, 0) + 1
    check("280 spaces with parameters (16,6,2,2); Tr(Pi_V E) = 6, 3, 2 in 70, 120, 90 cases", cnt == {6: 70, 3: 120, 2: 90}, str(cnt))

    print("\nSection 4. Examples")
    for ds in ((2, 2), (2, 3), (3, 3), (2, 4), (2, 2, 2)):
        Y, D = local(ds)
        V = Space(Y, D)
        M = V.M
        sig = (V.Q - eye(D).scale(Fr(M))).norm2() + 2 * V.Delta.norm2()
        if len(ds) == 2:
            a, b = ds
            f = Fr(D * (a - b) ** 2 * (a * a - 1) * (b * b - 1), D - 1)
            check(f"Proposition 9, {ds}: sigma equals the formula", sig == f, f"sigma={sig}")
        else:
            check(f"Proposition 9, {ds}: not extremal", sig > 0, f"sigma={sig}")
    S = (0, 1, 2, 4, 5, 8, 10)
    c = [sum((a - b) % 15 == r for a in S for b in S) for r in range(1, 15)]
    check("{0,1,2,4,5,8,10} is a (15,7,3) difference set, so |<v_i,v_j>|^2 = (7-3)/49 = 4/49", set(c) == {3} and Fr(4, 49) == Fr(15 - 7, 7 * 14))
    q = 13
    chi = [0] + [1 if any(x * x % q == a for x in range(1, q)) else -1 for a in range(1, q)]
    C = [[0] + [1] * q] + [[1] + [chi[(i - j) % q] for j in range(q)] for i in range(q)]
    sq = [[sum(C[i][k] * C[k][j] for k in range(q + 1)) for j in range(q + 1)] for i in range(q + 1)]
    check("Paley conference matrix of order 14: symmetric, C^2 = 13, so a real ETF of 14 vectors in R^7 exists",
          all(C[i][j] == C[j][i] for i in range(14) for j in range(14)) and all(sq[i][j] == 13 * (i == j) for i in range(14) for j in range(14)))
    ok = all(math.gcd(D, (D - 1) ** 2) == 1 and Fr(D, (D - 1) ** 2).denominator > 1 for D in range(3, 1001)) and all(Fr(D * (D - 2), 4).denominator == 4 for D in range(3, 1001, 2))
    check("Corollary 11: mu is not an integer, (i) all 3 <= D <= 1000, (ii) all odd D <= 1000", ok)

    print("\nSection 5. Proposition 12, Corollary 13")
    for D in (3, 4):
        oi = ol = oe = True
        for k in range(1, D):
            for M in (1, 2, D, D + 2):
                V = Space(random_space(D, M), D)
                Z = Space(herm_basis(D)[D * (D - 1):][:k], D)      # commuting, up to unitary equivalence the general case
                T = sum((inner(x @ z - z @ x, xd @ zd - zd @ xd) for x, xd in zip(V.Y, V.Yd) for z, zd in zip(Z.Y, Z.Yd)), Fr(0)) * D * D
                p = sum((inner(x, z) * inner(xd, zd) for x, xd in zip(V.Y, V.Yd) for z, zd in zip(Z.Y, Z.Yd)), Fr(0))
                left = T - Fr(2 * D * D, D - 1) * (k * M - (D - 1) * p)
                right = 2 * inner(V.Q - eye(D).scale(Fr(M)), Z.Q - eye(D).scale(Fr(k))) + 4 * inner(V.Delta, Z.Delta)
                oi &= left == right and 0 <= p <= k
                ol &= left ** 2 <= Fr(4 * D * D, D - 1) * k * (D - 1 - k) * (V.S() - V.bound())
                if k == D - 1:
                    oe &= T == 2 * D * D * (M - p)
        check(f"Proposition 12: scalar-splitting identity, D={D}", oi)
        check(f"Proposition 12: inequality, D={D}", ol)
        check(f"Proposition 12: for k = D-1 it becomes T = 2D^2(M-p), D={D}", oe)
    V = Space([b for b in herm_basis(3) if all(i < 2 and j < 2 for i, j in b.d)], 3)
    check("Corollary 13 is attained for D=3, k=1, M=3 (su(2) block)", V.M == 3 and V.S() == Fr(9, 1) * 3 * 2, f"S={V.S()}, Theorem 1 gives {V.bound()}")

    print(f"\n{'ALL CHECKS PASSED' if not FAIL else 'FAILED: ' + '; '.join(FAIL)}   [{time.time() - t0:.0f} s]")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
