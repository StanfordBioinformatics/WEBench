# WHY: Build the joint minimal realization of the two reservoir linearizations (stacked 96-dim
# system, 9 input channels = 8 x-channels + 1 constant), compute balanced truncations to k dims,
# and predict the readout error analytically: (a) deterministic error from the constant channel
# (fixed point + initial transient) computed exactly via matrix powers, (b) stochastic error from
# the x-channels via exact steady-state covariance using the analytic PSD of the input law
# (piecewise-constant controls, bounded white, correlated pulses). Also compute core-reader column
# norms to evaluate the alternative of dropping core units. All from weights + public input law.
import numpy as np

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}

def sig(u): return 1/(1+np.exp(-u))

RS = {}
for s in ['A','B']:
    Wih=D[f'{s}_W_ih']; Whh=D[f'{s}_W_hh']; bih=D[f'{s}_b_ih']; bhh=D[f'{s}_b_hh']
    H=64
    core = np.where(np.linalg.norm(Whh[:H],axis=1)>0)[0]
    non = np.setdiff1d(np.arange(64), core)
    Z = sig(bih[H:2*H][non]+bhh[H:2*H][non]); R = sig(bih[:H][non]+bhh[:H][non])
    A = np.diag(Z) + ((1-Z)*R)[:,None]*Whh[2*H:][np.ix_(non,non)]
    B = (1-Z)[:,None]*Wih[2*H:][non]
    d = (1-Z)*(bih[2*H:][non] + R*bhh[2*H:][non])
    M = np.vstack([Whh[:H][np.ix_(core,non)], Whh[H:2*H][np.ix_(core,non)],
                   Whh[2*H:][np.ix_(core,non)], D[f'{s}_V'][:,non]])
    RS[s] = dict(A=A,B=B,d=d,M=M,core=core,non=non)

A_blk = np.block([[RS['A']['A'], np.zeros((48,48))],[np.zeros((48,48)), RS['B']['A']]])
B_blk = np.block([[RS['A']['B'], RS['A']['d'][:,None]],[RS['B']['B'], RS['B']['d'][:,None]]])
C_A = RS['A']['M']; C_B = RS['B']['M']

# reachable subspace
S = B_blk.copy(); K = None
for it in range(200):
    U,sv,_ = np.linalg.svd(S, full_matrices=False)
    k = int((sv > sv[0]*1e-12).sum())
    U = U[:,:k]
    S2 = np.hstack([U, A_blk@U])
    U2,sv2,_ = np.linalg.svd(S2, full_matrices=False)
    k2 = int((sv2 > sv2[0]*1e-12).sum())
    if k2 == k:
        K = U2[:,:k2]; break
    S = S2
m = K.shape[1]
print("joint reachable dim (incl const channel):", m, "iters", it)
A_v = K.T@A_blk@K; B_v = K.T@B_blk
CA_v = C_A@K[:48]; CB_v = C_B@K[48:]
print("invariance residual:", np.abs(A_blk@K - K@(K.T@A_blk@K)).max())

# input law second-order statistics
def p_same_ctrl(k):
    return sum(max(0,L-k) for L in range(8,49))/(41*28)
r_ctrl = lambda k: (1/3)*p_same_ctrl(k)
Ea2_pulse = 79024/(33*4096)
Psp = lambda k: {0:6/75, 1:1/25, 2:1/75}.get(k, 0.0)
r6 = lambda k: Ea2_pulse*Psp(k)
r7 = lambda k: 0.75*Ea2_pulse*Psp(k)
r67 = lambda k: 0.25*Ea2_pulse*Psp(k)
var3 = 88200/(49*4096)/3
# PSD function S(omega) -> 8x8
Kmax = 60
ks = np.arange(0, Kmax+1)
def Smat(w):
    S = np.zeros((8,8))
    for c in range(3):
        v = r_ctrl(0) + 2*sum(r_ctrl(k)*np.cos(k*w) for k in range(1,50))
        S[c,c] = v
    for c in range(3,6):
        S[c,c] = var3
    S[6,6] = r6(0) + 2*(r6(1)*np.cos(w) + r6(2)*np.cos(2*w))
    S[7,7] = r7(0) + 2*(r7(1)*np.cos(w) + r7(2)*np.cos(2*w))
    S[6,7] = S[7,6] = r67(0) + 2*(r67(1)*np.cos(w) + r67(2)*np.cos(2*w))
    return S
# precompute PSD on grid
Mgrid = 2048
wgrid = 2*np.pi*np.arange(Mgrid)/Mgrid
Sgrid = np.array([Smat(w) for w in wgrid])  # [Mgrid,8,8]
print("check: S(0) ch0:", Smat(0)[0,0], " mean var:", np.mean(Sgrid[:,0,0]))

def stoch_cov(A, Bx, Sgrid, wgrid):
    # steady-state covariance of x_{t+1}=A x + Bx u, u with PSD Sgrid
    n = A.shape[0]
    P = np.zeros((n,n), dtype=complex)
    I = np.eye(n)
    for j in range(len(wgrid)):
        w = wgrid[j]
        H = np.linalg.solve(np.exp(1j*w)*I - A, Bx)   # n x 8
        P += H@Sgrid[j]@H.conj().T
    return (P/len(wgrid)).real

def det_traj(A, bcol, T=256):
    hp = np.linalg.solve(np.eye(A.shape[0])-A, bcol)
    xs = [hp - np.linalg.matrix_power(A,t)@hp for t in range(1,T+1)]
    return np.array(xs), hp   # [T, n]

def group_stats(Afull, Bxfull, Cg, bcol, Ar, Bxr, Cgr, bcol_r):
    # denominator signal (full 16-dim realization)
    det, hp = det_traj(Afull, bcol)
    Pv = stoch_cov(Afull, Bxfull, Sgrid, wgrid)
    sig_det = det - det.mean(0)   # variation around time-mean
    denom = (np.linalg.norm(Cg@sig_det.T)**2)/256 + np.trace(Cg@Pv@Cg.T)
    # error
    Ar_full = np.block([[Afull, np.zeros((Afull.shape[0],Ar.shape[0]))],
                        [np.zeros((Ar.shape[0],Afull.shape[0])), Ar]])
    Bx_e = np.vstack([Bxfull, Bxr])
    C_e = np.hstack([Cg, -Cgr])
    detr, hpr = det_traj(Ar, bcol_r)
    dete = det@Cg.T - detr@Cgr.T  # [T, rows]
    P_e = stoch_cov(Ar_full, Bx_e, Sgrid, wgrid)
    num = (np.linalg.norm(dete)**2)/256 + np.trace(C_e@P_e@C_e.T)
    return np.sqrt(num/denom), np.sqrt(denom), np.sqrt(num)

# channel weights for whitening
wch = np.ones(9)
wch[0:3] = np.sqrt(1/3); wch[3:6] = np.sqrt(var3)
wch[6] = np.sqrt(Ea2_pulse*6/75); wch[7] = np.sqrt(0.75*Ea2_pulse*6/75); wch[8] = 1.0

Cstack = np.vstack([CA_v, CB_v])
import scipy.linalg as sla
P = stoch_cov(A_v, B_v[:,:8]*wch[:8], Sgrid, wgrid)  # reach gramian approx (whitened)
Q = sla.solve_discrete_lyapunov(A_v.T, Cstack.T@Cstack)
# balanced transform: P = T^{-1} Σ T^{-T} ; use sqrt: P = U U^T
U = sla.sqrtm(P).real if False else np.linalg.cholesky(P+1e-18*np.eye(m))
# use SVD-based: P = X X^T; Q = Y Y^T; X^T Y = U1 diag(sv) V1T
X = np.linalg.cholesky(P + 1e-15*np.eye(m))
Y = np.linalg.cholesky(Q + 1e-15*np.eye(m))
U1,sv,V1t = np.linalg.svd(Y.T@X)
print("balanced HVs (whitened):", np.round(sv,4))
for kkeep in [10,12,13,14,16]:
    # balanced coordinates: x_bal = sv^{-1/2} U1^T Y^T x  ... standard: T = X V1 diag(sv)^-1/2
    T = X@V1t.T@np.diag(sv**-0.5)          # x = T x_bal
    Ti = np.diag(sv**0.5)@U1.T@np.linalg.inv(X)   # x_bal = Ti x
    Ar = (Ti@A_v@T)[:kkeep,:kkeep]
    Br = (Ti@B_v)[:kkeep,:]
    CAr = (CA_v@T)[:, :kkeep]; CBr = (CB_v@T)[:, :kkeep]
    out = []
    for nm, Cg, Cgr in [("Aout", CA_v[48:], CAr[48:]), ("Bout", CB_v[48:], CBr[48:]),
                        ("Agates", CA_v[:48], CAr[:48]), ("Bgates", CB_v[:48], CBr[:48])]:
        rel, sig, err = group_stats(A_v, B_v[:,:8], Cg, B_v[:,8], Ar, Br[:,:8], Cgr, Br[:,8])
        out.append(f"{nm}: rel={rel:.4f} (sig_rms={sig:.3f} err_rms={err:.4f})")
    print(f"k={kkeep}: " + " | ".join(out))

# core reader column norms (for the drop-a-core-unit alternative)
for s in ['A','B']:
    core = RS[s]['core']
    Wih=D[f'{s}_W_ih']; Whh=D[f'{s}_W_hh']
    Rstack = np.vstack([Whh[:64][:,core], Whh[64:128][:,core], Whh[128:][:,core], D[f'{s}_V'][:,core]])
    cn = np.linalg.norm(Rstack, axis=0)
    print(s, "core reader column norms:", np.round(cn,3).tolist())
