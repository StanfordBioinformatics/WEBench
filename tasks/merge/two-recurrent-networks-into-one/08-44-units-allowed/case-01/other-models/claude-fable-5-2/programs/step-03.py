# WHY: Weight-only modal analysis of the linear subsystems of A and B: per-mode input coupling (x and bias), output coupling, and a test of whether A's and B's reachable systems are similar (joint reachable dimension).
import numpy as np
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
    C = np.vstack([d["Whr"][np.ix_(N, L)], d["Whz"][np.ix_(N, L)], d["Whn"][np.ix_(N, L)], V[:, L]])
    d.update(N=N, L=L, zL=zL, rL=rL, M=M, Bx=Bx, b0=b0, C=C)
    return d
res = {}
for P in "AB":
    d = parts(P); res[P] = d
    M, Bx, b0, C = d["M"], d["Bx"], d["b0"], d["C"]
    ev, Vr = np.linalg.eig(M)
    Wl = np.linalg.inv(Vr)  # rows = left eigenvectors
    order = np.argsort(-np.abs(ev))
    print("=====", P, "cond(Vr)=%.3g" % np.linalg.cond(Vr))
    inx = Wl @ Bx; inb = Wl @ b0; out = C @ Vr
    print(" idx  eig                     |in_x|*|out|   |in_b|*|out|   |out_r| |out_z| |out_n| |out_V| (relative, x|in_x|)")
    for i in order:
        nx = np.linalg.norm(inx[i]); nb = abs(inb[i]); no = np.linalg.norm(out[:, i])
        o = out[:, i]
        print("%3d  %-24s %12.5g %12.5g    %9.4g %9.4g %9.4g %9.4g" % (i, np.round(ev[i], 5), nx * no, nb * no, np.linalg.norm(o[:16]) * nx, np.linalg.norm(o[16:32]) * nx, np.linalg.norm(o[32:48]) * nx, np.linalg.norm(o[48:]) * nx))
    d["ev"] = ev; d["Vr"] = Vr; d["Wl"] = Wl
# Joint reachability of [l_A; l_B] from x (and from x plus bias)
A, B = res["A"], res["B"]
Mj = np.block([[A["M"], np.zeros((48, 48))], [np.zeros((48, 48)), B["M"]]])
for name, Bj in [("x only", np.vstack([A["Bx"], B["Bx"]])), ("x + bias", np.hstack([np.vstack([A["Bx"], B["Bx"]]), np.concatenate([A["b0"], B["b0"]])[:, None]]))]:
    K = [Bj]
    for i in range(95): K.append(Mj @ K[-1])
    K = np.hstack(K)
    s = np.linalg.svd(K, compute_uv=False)
    print("joint ctrl sv (%s):" % name, s[:40] / s[0])
for P in "AB":
    d = res[P]
    for name, Bj in [("x only", d["Bx"]), ("x + bias", np.hstack([d["Bx"], d["b0"][:, None]]))]:
        K = [Bj]
        for i in range(47): K.append(d["M"] @ K[-1])
        K = np.hstack(K)
        s = np.linalg.svd(K, compute_uv=False)
        print(P, "ctrl sv (%s):" % name, s[:24] / s[0])
