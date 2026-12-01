# WHY: (1) Validate the measured state convention (y = V h + c) and recheck the exact backbone
# update. (2) Compute the reachable invariant subspace of the combined backbone linearization
# (expect ~16 dims: one shared latent system), reduce exactly, and verify Markov parameters.
# (3) Monte-Carlo the input law's autocorrelation R_x (input statistics only) and compute the
# latent state second moment, per-group optimal-projection error curves, and a 14-dim
# balanced truncation with affine (feedthrough+constant) corrections.
import numpy as np
D = dict(np.load("/work/srcs.npz"))
d1 = np.load("/work/pass_1.npz")
H=64
sig=lambda u: 0.5*(1+np.tanh(u/2))
# --- 1. state convention check
for src in ["A","B"]:
    V=D[f"{src}_V"]; c=D[f"{src}_c"]; h=d1[f"{src}__state"]; y=d1[f"{src}__outputs"]
    err=y-(h@V.T+c)
    print(f"{src}: ||y - (Vh+c)||_F = {np.linalg.norm(err):.3e}  (rel {np.linalg.norm(err)/np.linalg.norm(y):.3e})")
# --- 2. exact backbone update recheck (locate earlier bug)
X = np.load("/work/inputs.npy")
for src in ["A","B"]:
    Wih,Whh,bih,bhh=D[f"{src}_W_ih"],D[f"{src}_W_hh"],D[f"{src}_b_ih"],D[f"{src}_b_hh"]
    bb=np.where(np.linalg.norm(Wih[:H],axis=1)==0)[0]
    rho=sig(bih[:H][bb]+bhh[:H][bb]); zeta=sig(bih[H:2*H][bb]+bhh[H:2*H][bb])
    Win=Wih[2*H:][bb]; bin_=bih[2*H:][bb]; bhn=bhh[2*H:][bb]; G=Whh[2*H:][np.ix_(bb,bb)]
    hbb=d1[f"{src}__state"][:,:,bb]
    prev=np.concatenate([np.zeros((hbb.shape[0],1,len(bb))),hbb[:,:-1,:]],axis=1)
    pre=np.einsum('nti,hi->nth',X,Win)[..., :].copy()
    pre = np.einsum('nti,hi->nth',X,Win) + bin_ + rho[None,None,:]*(np.einsum('nth,hj->ntj',prev,G)+bhn)
    pred=(1-zeta)[None,None,:]*np.tanh(pre)+zeta[None,None,:]*prev
    err=hbb-pred
    print(f"{src}: exact-model residual: max {np.abs(err).max():.3e} std {err.std():.3e}; argmax seq/t/unit {np.unravel_index(np.abs(err).argmax(), err.shape)}")
    # per-sequence residual std
    print("   per-seq err std:", np.round(err.std(axis=(1,2)),6))
# --- 3. combined linearization
def linsys(src):
    Wih,Whh,bih,bhh,V=D[f"{src}_W_ih"],D[f"{src}_W_hh"],D[f"{src}_b_ih"],D[f"{src}_b_hh"],D[f"{src}_V"]
    bb=np.where(np.linalg.norm(Wih[:H],axis=1)==0)[0]; core=np.setdiff1d(np.arange(H),bb)
    rho=sig(bih[:H][bb]+bhh[:H][bb]); zeta=sig(bih[H:2*H][bb]+bhh[H:2*H][bb])
    G=Whh[2*H:][np.ix_(bb,bb)]
    M=np.diag(zeta)+np.diag((1-zeta)*rho)@G
    B=np.diag(1-zeta)@Wih[2*H:][bb]
    d=np.diag(1-zeta)@(bih[2*H:][bb]+rho*bhh[2*H:][bb])
    C=np.vstack([Whh[:H][np.ix_(core,bb)],Whh[H:2*H][np.ix_(core,bb)],Whh[2*H:][np.ix_(core,bb)],V[:,bb]])
    return M,B,d,C,core,bb
MA,BA,dA,CA,cA_,bbA=linsys("A"); MB,BB2,dB,CB,cB_,bbB=linsys("B")
nA,nB=len(bbA),len(bbB); n=nA+nB
M=np.block([[MA,np.zeros((nA,nB))],[np.zeros((nB,nA)),MB]])
Bm=np.vstack([BA,BB2]); dc=np.concatenate([dA,dB])
C=np.block([[CA,np.zeros((CA.shape[0],CB.shape[1]))],[np.zeros((CB.shape[0],CA.shape[1])),CB]])
Baug=np.column_stack([Bm,dc])
K=[Baug]
for j in range(1,n): K.append(M@K[-1])
Kmat=np.hstack(K); s=np.linalg.svd(Kmat,compute_uv=False)
print("combined Krylov sv [14:22]:", np.round(s[14:22],8))
print("rank at 1e-6,1e-8,1e-10,1e-12:", [int((s>t*s[0]).sum()) for t in [1e-6,1e-8,1e-10,1e-12]])
r=16
U,sk,Vt=np.linalg.svd(Kmat,full_matrices=False)
V=U[:,:r]
print("invariance residual ||MV - V(V^T M V)||:", np.linalg.norm(M@V - V@(V.T@M@V))/np.linalg.norm(M))
print("B in span:", np.linalg.norm(Bm - V@(V.T@Bm))/np.linalg.norm(Bm), " d in span:", np.linalg.norm(dc - V@(V.T@dc))/np.linalg.norm(dc))
M16=V.T@M@V; B16=V.T@Bm; d16=V.T@dc; C16=C@V
# Markov parameter check
MK=[]
P=Bm; P16=B16
for j in range(60):
    MK.append(np.linalg.norm(C@P - C16@P16)/np.linalg.norm(C@P))
    P=M@P; P16=M16@P16
print("Markov param relative errors (max over 60):", max(MK))
np.savez("/work/latent16.npz", M16=M16,B16=B16,d16=d16,C16=C16,V=V,
         cAr=slice(0,16),bbA=bbA,bbB=bbB,coreA=cA_,coreB=cB_)
# --- 4. input law autocorrelation (input statistics only)
rng=np.random.default_rng(123)
def law_inputs(rng,T):
    X=np.zeros((T,8))
    for ch in range(3):
        t=0
        while t<T:
            Lg=int(rng.integers(8,49)); v=int(rng.integers(-64,65))/64.
            X[t:min(t+Lg,T),ch]=v; t+=Lg
    for ch in range(3,6):
        k=int(rng.integers(16,65)); X[:,ch]=rng.integers(-k,k+1,T)/64.
    t=0
    while t<T:
        if rng.random()<1/24:
            dd=int(rng.integers(1,4)); k=int(rng.integers(32,65)); a=k/64.*(1 if rng.random()<.5 else -1)
            c7=a if rng.random()<.5 else (-a if rng.random()<.5 else 0.)
            X[t:min(t+dd,T),6]=a; X[t:min(t+dd,T),7]=c7; t+=dd
        else: t+=1
    return X
NS=1500; T=256
XS=np.array([law_inputs(rng,T) for _ in range(NS)])
Xf=XS.reshape(-1,8); Sigx=np.cov(Xf.T)
Rx=np.zeros((T,8,8))
for tau in range(T):
    a=XS[:,:T-tau,:].reshape(-1,8); b=XS[:,tau:,:].reshape(-1,8)
    mu=a.mean(0)
    Rx[tau]=((a-mu).T@(b-mu))/len(a)
print("Sigx diag:", np.round(np.diag(Sigx),5))
print("Rx(1) diag:", np.round(np.diag(Rx[1]),5), " Rx(10) diag:", np.round(np.diag(Rx[10]),5), " Rx(47) diag:", np.round(np.diag(Rx[47]),7))
# --- 5. latent state second moment under the law
J=700
Wj=np.zeros((J+1,16,8))
Pj=np.eye(16)*0.0
Wj[0]=B16
for j in range(1,J+1):
    Wj[j]=M16@Wj[j-1]
mu16=np.linalg.solve(np.eye(16)-M16,d16)
Smat=np.zeros((16,16))
for tau in range(0,T):
    if np.abs(Rx[tau]).max()<1e-12 and tau>50: break
    Wf=Wj[tau:]; Wb=Wj[:J+1-tau]
    Ut=np.einsum('khi,ij,kjl->hl',Wf,Rx[tau],Wb)
    Smat=Smat+Ut
    if tau>0: Smat=Smat+Ut.T
S2=Smat+np.outer(mu16,mu16)
ev=np.linalg.eigvalsh(S2)[::-1]
print("latent second-moment eigs:", np.round(ev,10))
np.savez("/work/stats.npz", Sigx=Sigx, Rx=Rx[:tau], mu16=mu16, S2=S2, M16=M16,B16=B16,d16=d16,C16=C16)
# --- 6. per-group optimal projection errors
rows={"A_r":slice(0,16),"A_z":slice(16,32),"A_n":slice(32,48),"A_V":slice(48,52),
      "B_r":slice(52,66),"B_z":slice(66,80),"B_n":slice(80,94),"B_V":slice(94,98)}
w,EV=np.linalg.eigh(S2); Ssqrt=EV@np.diag(np.clip(w,0,None)**0.5)@EV.T
Gm=Ssqrt@C16.T@C16@Ssqrt
gw,GE=np.linalg.eigh(Gm); gw=gw[::-1]; GE=GE[:,::-1]
# projection basis in state space: directions = Ssqrt@GE columns
tot=gw.sum()
print("total signal power:", tot)
for k in [12,13,14,15,16]:
    print(f"opt proj k={k}: overall rel err {np.sqrt(gw[k:].sum()/tot):.4e}")
    Pk=Ssqrt@GE[:,:k]   # 16 x k basis of the projected coordinates: state -> Pk coords? use projector
    # projector onto span: states x -> proj = Ssqrt GE_k GE_k^T Ssqrt^{-1} x ; compute errors directly
    # error cov per group: E||C_g (z - proj z)||^2 = tr(C_g (I-PI) S2 (I-PI)^T C_g^T)
    PIbasis=Ssqrt@GE[:,:k]
    # coordinates: any state z: proj = PIbasis @ (PIbasis^T S2^{-1} z)? Use: proj matrix = PIbasis @ pinv... 
    # Simpler: transform y = S2^{-1/2} z (whitened); proj in whitened space onto GE_k.
    # err per group = tr(C_g Ssqrt (I-GE_k GE_k^T) Ssqrt C_g^T) using whitened coords
    Rm=np.eye(16)-GE[:,:k]@GE[:,:k].T
    for gname,sl in rows.items():
        Cg=C16[sl]
        e= np.trace(Cg@Ssqrt@Rm@Ssqrt@Cg.T)
        p= np.trace(Cg@S2@Cg.T)
        print(f"    {gname}: rel err {np.sqrt(e/p):.4e}  (power {p:.4f})")
