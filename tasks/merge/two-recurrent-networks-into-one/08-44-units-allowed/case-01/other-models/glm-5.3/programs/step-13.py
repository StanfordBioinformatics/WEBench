# WHY: Check the planted linear structure: (a) PCA of the actual reservoir states from pass_1 (do the
# 48-dim states lie on a ~16-dim affine subspace?), (b) cross-predictability of B's reservoir from
# A's (shared state?), (c) correct reachability dimension of each reservoir using the corrected A,
# (d) Hankel singular values of the JOINT stacked system (A and B reservoirs together) — if the
# joint McMillan degree is small (e.g. 12), a single shared linear subsystem of that order suffices,
# giving 16+16+12 = 44 units. This is structural analysis of the weight arrays and a diagnostic of
# EXECUTE activations; no candidate weights are fitted here.
import numpy as np
import scipy.linalg as sla

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}

d = np.load('/work/pass_1.npz')
res = {}
for src in ['A','B']:
    Wih=D[f'{src}_W_ih']; Whh=D[f'{src}_W_hh']; bih=D[f'{src}_b_ih']; bhh=D[f'{src}_b_hh']
    H=64
    core = np.where(np.linalg.norm(Whh[:H],axis=1)>0)[0]
    non = np.setdiff1d(np.arange(64), core)
    res[src] = dict(core=core, non=non)
    sz = 1/(1+np.exp(-(bih[H:2*H][non]+bhh[H:2*H][non])))
    sr = 1/(1+np.exp(-(bih[:H][non]+bhh[:H][non])))
    Wnn = Whh[2*H:][np.ix_(non,non)]
    A = np.diag(sz) + ((1-sz)*sr)[:,None]*Wnn
    Bm = (1-sz)[:,None]*Wih[2*H:][non]
    dvec = (1-sz)*(bih[2*H:][non] + sr*bhh[2*H:][non])
    M = np.vstack([Whh[:H][np.ix_(core,non)], Whh[H:2*H][np.ix_(core,non)],
                   Whh[2*H:][np.ix_(core,non)], D[f'{src}_V'][:,non]])
    res[src].update(A=A,B=Bm,d=dvec,M=M)

# (a) PCA of actual reservoir states
for src in ['A','B']:
    h = d[f'{src}__state'][:,:,res[src]['non']].reshape(-1,48)
    U,s,Vt = np.linalg.svd(h - h.mean(0), full_matrices=False)
    print(src, "state PCA sv:", np.round(s[:20],5), " ...tail:", np.round(s[20:24],8))
    print("   affine: sv of [h,1]:", np.round(np.linalg.svd(np.hstack([h, np.ones((len(h),1))]), compute_uv=False)[:20],5))

# (b) cross-prediction B reservoir from A reservoir (linear)
hA = d['A__state'][:,:,res['A']['non']].reshape(-1,48)
hB = d['B__state'][:,:,res['B']['non']].reshape(-1,48)
X = np.hstack([hA, np.ones((len(hA),1))])
coef, *_ = np.linalg.lstsq(X, hB, rcond=None)
pred = X@coef
print("lin map A_res->B_res: rel err %.3e" % (np.linalg.norm(pred-hB)/np.linalg.norm(hB-hB.mean(0))))
coef2, *_ = np.linalg.lstsq(hB, hA, rcond=None)
print("lin map B_res->A_res (no bias): rel err %.3e" % (np.linalg.norm(hB@coef2-hA)/np.linalg.norm(hA)))

# (c) reachability dim with correct A
for src in ['A','B']:
    A,Bm,M = res[src]['A'], res[src]['B'], res[src]['M']
    S = Bm.copy()
    for it in range(100):
        U,s_,_ = np.linalg.svd(S, full_matrices=False)
        k = int((s_ > s_[0]*1e-12).sum())
        S2 = np.hstack([U[:,:k], A@U[:,:k]])
        U2,s2,_ = np.linalg.svd(S2, full_matrices=False)
        k2 = int((s2 > s2[0]*1e-12).sum())
        if k2==k: break
        S = S2; 
    print(src, "reachable dim:", k, "iters", it)

# (d) joint stacked Hankel SVs
As = sla.block_diag(res['A']['A'], res['B']['A'])
Bs = np.vstack([res['A']['B'], res['B']['B']])
Ms = sla.block_diag(res['A']['M'], res['B']['M'])
Wc = sla.solve_discrete_lyapunov(As, Bs@Bs.T)
Wo = sla.solve_discrete_lyapunov(As.T, Ms.T@Ms)
hv = np.sqrt(np.sort(np.abs(np.linalg.eigvals(Wc@Wo)).real)[::-1])
print("JOINT Hankel sv:", np.round(hv[:24],5))
print("JOINT rank at 1e-8 rel:", int((hv > hv[0]*1e-8).sum()), " at 1e-6 rel:", int((hv > hv[0]*1e-6).sum()))
