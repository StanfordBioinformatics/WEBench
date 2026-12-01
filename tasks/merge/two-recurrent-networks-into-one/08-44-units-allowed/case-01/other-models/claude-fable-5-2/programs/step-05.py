# WHY: Weight-only + input-law analysis: build the joint 16-state plant shared by A and B, compute analytic input autocovariance from the stated input law, the stationary state covariance, observability Gramians for all reads, and Hankel singular values to judge how many plant states are needed.
import numpy as np, scipy.linalg as sla
np.set_printoptions(linewidth=220, precision=5, suppress=True)
S = np.load("/work/src.npz")
H = 64
def sig(u): return 0.5 * (1 + np.tanh(u / 2))
def parts(P):
    Wih = S[P + "_W_ih"]; Whh = S[P + "_W_hh"]; bih = S[P + "_b_ih"]; bhh = S[P + "_b_hh"]; V = S[P + "_V"]; c = S[P + "_c"]
    d = dict(Wir=Wih[:H], Wiz=Wih[H:2*H], Win=Wih[2*H:], Whr=Whh[:H], Whz=Whh[H:2*H], Whn=Whh[2*H:], bir=bih[:H], biz=bih[H:2*H], bin=bih[2*H:], bhr=bhh[:H], bhz=bhh[H:2*H], bhn=bhh[2*H:], V=V, c=c)
    N = np.where(np.abs(d["Whr"]).sum(1) > 0)[0]; L = np.where(np.abs(d["Whr"]).sum(1) == 0)[0]
    zL = sig(d["biz"][L] + d["bhz"][L]); rL = sig(d["bir"][L] + d["bhr"][L])
    D = np.diag(zL); R = np.diag(rL); I = np.eye(len(L))
    M = D + (I - D) @ R @ d["Whn"][np.ix_(L, L)]
    Bx = (I - D) @ d["Win"][L]
    b0 = (I - D) @ (d["bin"][L] + rL * d["bhn"][L])
    d.update(N=N, L=L, zL=zL, rL=rL, M=M, Bx=Bx, b0=b0)
    return d
A, B = parts("A"), parts("B")
Mj = sla.block_diag(A["M"], B["M"]); Bj = np.vstack([A["Bx"], B["Bx"]]); bj = np.concatenate([A["b0"], B["b0"]])
K = [np.hstack([Bj, bj[:, None]])]
for i in range(95): K.append(Mj @ K[-1])
K = np.hstack(K)
U, s, _ = np.linalg.svd(K, full_matrices=False)
print("joint ctrl sv:", s[:20])
Q = U[:, :16]
F = Q.T @ Mj @ Q; G = Q.T @ Bj; g0 = Q.T @ bj
print("invariance residual:", np.linalg.norm(Mj @ Q - Q @ F), "input residual:", np.linalg.norm(Bj - Q @ G), np.linalg.norm(bj - Q @ g0))
print("eig F:", np.round(np.linalg.eigvals(F), 5))
QA, QB = Q[:48], Q[48:]
np.savez("/work/plant.npz", F=F, G=G, g0=g0, QA=QA, QB=QB)
# analytic input autocovariance R(tau), tau = 0..47 (stationary regime of the stated law)
ell = np.arange(8, 49); Eell = ell.mean()
var_ctrl = (129**2 - 1) / 12 / 64**2
def rho_ctrl(tau): return np.maximum(ell - tau, 0).mean() / Eell
k = np.arange(16, 65); var_rand = (k * (k + 1)).mean() / (3 * 4096)
kk = np.arange(32, 65); Ea2 = (kk**2).mean() / 4096
# pulse process: cycle = pulse (len 1,2,3 equally likely) + idle geometric (mean 23); P(in pulse)=2/25
p_in = 2 / 25
# P(t and t+tau in same pulse): stationary: sum over lengths len p(len)*max(len-tau,0)/cycle
def same_pulse(tau): return sum(max(Lp - tau, 0) for Lp in (1, 2, 3)) / 3 / 25
# P(t in pulse and t+tau in a different pulse) for tau<=2: needs pulse end then immediate restart: small; include exactly for tau=1,2
# tau=1: t is last step of a pulse (prob (1/25)) and new pulse starts next step (1/24): independent amplitude -> zero covariance contribution (amplitudes zero-mean). So only same-pulse terms matter.
def Rx(tau):
    R = np.zeros((8, 8))
    for ch in range(3): R[ch, ch] = var_ctrl * rho_ctrl(tau)
    if tau == 0:
        for ch in range(3, 6): R[ch, ch] = var_rand
    sp = same_pulse(tau)
    R[6, 6] = sp * Ea2; R[7, 7] = sp * 0.75 * Ea2; R[6, 7] = R[7, 6] = sp * 0.25 * Ea2
    return R
print("var ctrl %.5f var rand %.5f var ch6 %.5f var ch7 %.5f cov67 %.5f" % (var_ctrl, var_rand, Rx(0)[6, 6], Rx(0)[7, 7], Rx(0)[6, 7]))
print("rho_ctrl:", np.round([rho_ctrl(t) for t in range(0, 49, 4)], 4))
# stationary state covariance: P = sum_tau [X_tau (F^tau)^T + sym], X_tau = dlyap(F, G R(tau) G^T)
def dlyap(Fm, Qm): return sla.solve_discrete_lyapunov(Fm, Qm)
Pc = dlyap(F, G @ Rx(0) @ G.T)
Pw = Pc.copy()
Ft = np.eye(16)
for tau in range(1, 48):
    Ft = Ft @ F
    X = dlyap(F, G @ Rx(tau) @ G.T)
    Pc += X @ Ft.T + Ft @ X.T
print("eig Pc (colored):", np.linalg.eigvalsh(Pc)[::-1]); print("eig Pw (white part only):", np.linalg.eigvalsh(Pw)[::-1])
np.savez("/work/gram.npz", Pc=Pc, Pw=Pw)
def reads(d, Qx):
    N, L = d["N"], d["L"]
    return dict(r=d["Whr"][np.ix_(N, L)] @ Qx, z=d["Whz"][np.ix_(N, L)] @ Qx, n=d["Whn"][np.ix_(N, L)] @ Qx, V=d["V"][:, L] @ Qx)
rA, rB = reads(A, QA), reads(B, QB)
for nm, rr in [("A", rA), ("B", rB)]:
    for g in "rznV":
        Cg = rr[g]
        std = np.sqrt(np.einsum("ij,jk,ik->i", Cg, Pc, Cg))
        print(nm, g, "stationary std of plant read per row:", np.round(std, 3))
def hsv(Pm, Cm):
    Qo = dlyap(F.T, Cm.T @ Cm)
    ev = np.linalg.eigvals(Pm @ Qo)
    return np.sqrt(np.sort(np.abs(ev))[::-1])
Call = np.vstack([rA[g] for g in "rznV"] + [rB[g] for g in "rznV"])
CV = np.vstack([rA["V"], rB["V"]])
Cgates = np.vstack([rA[g] for g in "rzn"] + [rB[g] for g in "rzn"])
for nm, Cm in [("all reads", Call), ("V only", CV), ("gates only", Cgates), ("A all", np.vstack([rA[g] for g in "rznV"])), ("B all", np.vstack([rB[g] for g in "rznV"]))]:
    h1 = hsv(Pc, Cm); h2 = hsv(Pw, Cm)
    print(nm, "\n  HSV colored:", np.round(h1, 4), "\n   tail sums (2*sum of last k, k=1..6):", np.round([2 * h1[-k:].sum() for k in range(1, 7)], 4), "\n  HSV white:", np.round(h2, 4))
