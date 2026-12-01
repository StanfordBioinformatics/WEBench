# WHY: Correct the reservoir linearization: h_t = diag(sig(z)) h_{t-1} + diag((1-sig z)*sig r) Wnn h_{t-1}
# + (1-z)W_in x + (1-z)(b_in + r b_hn). The previous block wrongly used diag(1-sig z) as the leak.
# Then compute stability and, crucially, the MINIMAL REALIZATION dimension of the map
# (x_{1:t}) -> (M h_t) where M stacks all readers (core gate rows + output rows). If the
# unobservable invariant subspace of (A, M) is large, the reservoir's effect is low-dimensional
# and can be reproduced exactly with few units.
import numpy as np
from scipy.linalg import null_space

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}

for src in ['A','B']:
    Wih=D[f'{src}_W_ih']; Whh=D[f'{src}_W_hh']; bih=D[f'{src}_b_ih']; bhh=D[f'{src}_b_hh']
    H=64
    core = np.where(np.linalg.norm(Whh[:H],axis=1)>0)[0]
    non = np.setdiff1d(np.arange(64), core)
    sz = 1/(1+np.exp(-(bih[H:2*H][non]+bhh[H:2*H][non])))
    sr = 1/(1+np.exp(-(bih[:H][non]+bhh[:H][non])))
    Wnn = Whh[2*H:][np.ix_(non,non)]
    A = np.diag(sz) + ((1-sz)*sr)[:,None]*Wnn
    B = (1-sz)[:,None]*Wih[2*H:][non]
    d = (1-sz)*(bih[2*H:][non] + sr*bhh[2*H:][non])
    M = np.vstack([Whh[:H][np.ix_(core,non)],
                   Whh[H:2*H][np.ix_(core,non)],
                   Whh[2*H:][np.ix_(core,non)],
                   D[f'{src}_V'][:,non]])
    ev = np.linalg.eigvals(A)
    print("="*30, src)
    print("correct A |eig| sorted top:", np.round(np.sort(np.abs(ev))[::-1][:12],4))
    print("stable?", np.all(np.abs(ev)<1))
    # unobservable invariant subspace: largest A-invariant subspace inside null(M)
    Stack = M.copy()
    Uo = null_space(Stack)
    dimo = Uo.shape[1]
    for it in range(80):
        Stack = np.vstack([Stack, M@np.linalg.matrix_power(A, it+1)])
        Unew = null_space(Stack)
        if Unew.shape[1] == dimo:
            # converged
            break
        dimo = Unew.shape[1]
    print("unobservable invariant dim:", dimo, "after", it, "iters -> minimal dim =", 48-dimo)
    # save for later
    np.savez(f'/work/{src}_reservoir.npz', A=A, B=B, d=d, M=M, sz=sz, sr=sr,
             core=core, non=non)
    # Hankel singular values via balanced truncation (reachability/observability gramians)
    # solve Lyapunov: Wc = A Wc A^T + B B^T ; Wo = A^T Wo A + M^T M
    import scipy.linalg as sla
    Wc = sla.solve_discrete_lyapunov(A, B@B.T)
    Wo = sla.solve_discrete_lyapunov(A.T, M.T@M)
    # Hankel sv = sqrt(eig(Wc Wo))
    hv = np.sqrt(np.sort(np.abs(np.linalg.eigvals(Wc@Wo)))[::-1].real)
    print("Hankel singular values:", np.round(hv, 5))
