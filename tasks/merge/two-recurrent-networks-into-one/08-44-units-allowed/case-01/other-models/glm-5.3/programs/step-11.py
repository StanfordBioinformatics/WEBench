# WHY: Linearize the reservoir (valid since its pre-activations are ~0.05): h_t = A h_{t-1} + B x_t + d.
# Then compute (a) the reachable invariant subspace K from inputs and the fixed point,
# (b) whether the readers (core gate rows W_*n, output rows Vn) factor through K,
# (c) the minimal realization dimension after removing unobservable directions,
# (d) the joint minimal dimension for A and B together,
# (e) the linearization error vs the actual states measured in pass_1 (diagnostic).
import numpy as np

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}

def reservoir(src):
    Wih=D[f'{src}_W_ih']; Whh=D[f'{src}_W_hh']; bih=D[f'{src}_b_ih']; bhh=D[f'{src}_b_hh']
    H=64
    non = np.setdiff1d(np.arange(64), np.where(np.linalg.norm(Whh[:H],axis=1)>0)[0])
    z = bih[H:2*H][non]+bhh[H:2*H][non]; r = bih[:H][non]+bhh[:H][non]
    sz = 1/(1+np.exp(-z)); sr = 1/(1+np.exp(-r))
    Wnn = Whh[2*H:][np.ix_(non,non)]
    A = np.diag(1-sz) + (1-sz)[:,None]*sr[:,None]*Wnn
    B = np.diag(1-sz) @ Wih[2*H:][non]
    d = (1-sz)*(bih[2*H:][non] + sr*bhh[2*H:][non])
    M = np.vstack([Whh[:H][np.ix_(np.where(np.linalg.norm(Whh[:H],axis=1)>0)[0],non)],
                   Whh[H:2*H][np.ix_(np.where(np.linalg.norm(Whh[:H],axis=1)>0)[0],non)],
                   Whh[2*H:][np.ix_(np.where(np.linalg.norm(Whh[:H],axis=1)>0)[0],non)],
                   D[f'{src}_V'][:,non]])
    return A,B,d,M,sz,sr,non

def orth_basis(S, tol=1e-9):
    U,s,_ = np.linalg.svd(S, full_matrices=False)
    k = int((s > s[0]*tol).sum())
    return U[:,:k]

for src in ['A','B']:
    A,B,d,M,sz,sr,non = reservoir(src)
    hp = np.linalg.solve(np.eye(48)-A, d)
    # reachable invariant hull
    S = np.hstack([B, hp[:,None]])
    for it in range(60):
        U = orth_basis(S)
        S2 = np.hstack([U, A@U])
        U2 = orth_basis(S2)
        if U2.shape[1]==U.shape[1]: break
        S = S2
    K = orth_basis(S); mK = K.shape[1]
    res_M = M - M@K@K.T
    print("="*30, src)
    print("reachable hull dim K =", mK, " (iter", it, ")")
    print("reader factorization err: max %.3e  rel %.3e" % (np.abs(res_M).max(), np.abs(res_M).max()/np.abs(M).max()))
    # minimal: remove unobservable invariant subspace of K
    Rk = M@K   # rows as functionals on K-coords
    # unobservable: v in K with Rk A_K^j v = 0
    AK = K.T@A@K
    V = np.eye(mK)
    Uo = None
    Scur = np.eye(mK)
    # iterate: U = {v: Rk v=0, Rk A v = 0, ...} via nullspace of stacking
    Stack = Rk
    Uo = orth_basis(Stack.T)  # nullspace via svd on Stack? use scipy null_space
    from scipy.linalg import null_space
    Uo = null_space(Rk)
    for _ in range(60):
        Stack = np.vstack([Stack, Rk@AK])
        Unew = null_space(Stack)
        if Unew.shape[1]==Uo.shape[1]: break
        Uo = Unew
    print("unobservable dim in K:", Uo.shape[1], " -> minimal dim:", mK - Uo.shape[1])
    # eigenvalues of AK
    ev = np.linalg.eigvals(AK)
    print("AK |eig| top10:", np.round(np.sort(np.abs(ev))[::-1][:10],4))
    np.save(f'/work/{src}_res.npz', A=A,B=B,d=d,M=M,K=K,hp=hp,sz=sz,sr=sr,non=non)
