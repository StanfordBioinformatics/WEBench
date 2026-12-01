# WHY: Build the complete design machinery (all computations on weights + the public input law):
# (1) validate the analytic input-law PSD against Monte-Carlo (input statistics only),
# (2) dimension counts of the plant's reachable subspaces,
# (3) the exact group-wise objective for a 12-dim reduced plant model
#     (deterministic transient simulated exactly; stochastic part via the analytic PSD),
# (4) the merged-GRU builder (44 units: 16 A-core + 16 B-core + 12 plant, plant scaled by kappa
#     so its units are exactly linear GRU units with constant gates),
# (5) the balanced-truncation k=12 baseline candidate.
import numpy as np, scipy.linalg as sla

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}

j = np.load('/work/joint.npz')
K=j['K']; A_v=j['A_v']; B_v=j['B_v']; CA_v=j['CA_v']; CB_v=j['CB_v']
coreA=j['coreA']; coreB=j['coreB']; nonA=j['nonA']; nonB=j['nonB']
m=16; Bx=B_v[:,:8].copy(); d_v=B_v[:,8].copy()

# ---- analytic PSD of the public input law ----
def p_same(k): return sum(max(0,L-k) for L in range(8,49))/(41*28)
Ea2=79024/(33*4096); var3=88200/(49*4096)/3
def Psp(k): return {0:6/75,1:3/75,2:1/75}.get(k,0.0)
def rlag(a_,b_,k):
    if a_!=b_:
        return 0.25*Ea2*Psp(k) if {a_,b_}=={6,7} else 0.0
    if a_<=2: return (1/3)*p_same(k)
    if a_<=5: return var3 if k==0 else 0.0
    return (0.75*Ea2 if a_==7 else Ea2)*Psp(k)
def Smat(w):
    S=np.zeros((8,8))
    for a_ in range(8):
        for b_ in range(8):
            S[a_,b_]=rlag(a_,b_,0)+2*sum(rlag(a_,b_,k)*np.cos(k*w) for k in range(1,49))
    return S

# ---- MC validation of the lag covariances (input law only, no network) ----
rng=np.random.default_rng(7)
def gen_seq(rng,T):
    x=np.zeros((T,8))
    for c in range(3):
        t=0
        while t<T:
            L=int(rng.integers(8,49)); v=int(rng.integers(-64,65))/64.
            x[t:min(t+L,T),c]=v; t+=L
    for c in range(3,6):
        a=int(rng.integers(16,65))/64.
        vals=np.round(rng.uniform(-a,a,T)*64)/64.
        x[:,c]=np.clip(vals,-a,a)
    t=0
    while t<T:
        if rng.random()<1/24:
            L=int(rng.integers(1,4)); a=int(rng.integers(32,65))/64.
            if rng.random()<0.5: a=-a
            u=rng.random(); v7=a if u<0.5 else (-a if u<0.75 else 0.)
            for s_ in range(t,min(t+L,T)): x[s_,6]=a; x[s_,7]=v7
            t+=L
        else: t+=1
    return x
NS,TS=200,2048
Xs=np.stack([gen_seq(rng,TS) for _ in range(NS)])
print("PSD validation (analytic rlag(k) vs MC):")
for (a_,b_,k) in [(0,0,0),(0,0,1),(0,0,8),(0,0,30),(1,2,0),(3,3,0),(4,5,1),(6,6,0),(6,7,0),(7,7,0),(6,6,1),(6,7,1)]:
    mc=np.mean(Xs[:,:,a_]*Xs[:,:,b_]) if k==0 else np.mean(Xs[:,:-k,a_]*Xs[:,k:,b_])
    print(f"  ({a_},{b_}) lag{k}: analytic {rlag(a_,b_,k):.6f}  MC {mc:.6f}")

Mgrid=4096; wgrid=2*np.pi*np.arange(Mgrid)/Mgrid
Sgrid=np.array([Smat(w) for w in wgrid])
def state_cov(A,Bm):
    n=A.shape[0]; I=np.eye(n)
    L=np.linalg.solve(np.exp(1j*wgrid)[:,None,None]*I[None]-A[None],
                      np.broadcast_to(Bm,(Mgrid,n,Bm.shape[1])).copy())
    P=np.einsum('mik,mkl,mjl->ij',L,Sgrid,L.conj())
    return P.real/Mgrid
P=state_cov(A_v,Bx); vstar=np.linalg.solve(np.eye(m)-A_v,d_v)

# ---- dimension counts ----
def krylov_dim(A, Bs):
    S=Bs.copy()
    for it in range(100):
        U,sv,_=np.linalg.svd(S,full_matrices=False)
        k=int((sv>sv[0]*1e-12).sum()); U=U[:,:k]
        S2=np.hstack([U,A@U])
        U2,sv2,_=np.linalg.svd(S2,full_matrices=False)
        k2=int((sv2>sv2[0]*1e-12).sum())
        if k2==k: return k
        S=S2
print("dim x-reachable:",krylov_dim(A_v,Bx), " dim bias-Krylov:",krylov_dim(A_v,d_v[:,None]))

# ---- objective ----
groups={'A_g':(0,48),'B_g':(48,96),'A_o':(96,100),'B_o':(100,104)}
C_all=np.vstack([CA_v,CB_v])
def det_sim(A,d,T=256):
    xs=np.zeros((T,A.shape[0])); s=np.zeros(A.shape[0])
    for t in range(T): s=A@s+d; xs[t]=s
    return xs
vd=det_sim(A_v,d_v); sigdet=vd-vstar
def objective(A_r,B_r,d_r,Tt):
    k=A_r.shape[0]
    ur=np.linalg.solve(np.eye(k)-A_r,d_r)
    off=C_all@(vstar-Tt@ur)
    ud=det_sim(A_r,d_r)
    A_e=sla.block_diag(A_v,A_r); B_e=np.vstack([Bx,B_r])
    P_e=state_cov(A_e,B_e)
    res={}
    for g,(a,b) in groups.items():
        Cg=C_all[a:b]
        errd=Cg@vd.T - Cg@Tt@ud.T - off[a:b,None]
        Ed=(errd**2).sum()
        Eg=np.hstack([Cg,-Cg@Tt])
        Es=256*np.trace(Eg@P_e@Eg.T)
        Sd=((Cg@sigdet.T)**2).sum(); Ss=256*np.trace(Cg@P@Cg.T)
        res[g]=(Ed+Es, Sd+Ss, np.sqrt((Ed+Es)/(Sd+Ss)))
    return res

# ---- balanced truncation k=12 baseline ----
a3=np.load('/work/analysis3.npz')
A_b=a3['A_b']; Bfb=a3['Bfull_b']; Tf=a3['Tf']
for kk in [12,13,14]:
    A_r=A_b[:kk,:kk]; B_r=Bfb[:kk,:8]; d_r=Bfb[:kk,8]; Tt=Tf[:,:kk]
    r=objective(A_r,B_r,d_r,Tt)
    print(f"BT k={kk}: " + " | ".join(f"{g} rel={v[2]*100:.2f}%" for g,v in r.items()))
