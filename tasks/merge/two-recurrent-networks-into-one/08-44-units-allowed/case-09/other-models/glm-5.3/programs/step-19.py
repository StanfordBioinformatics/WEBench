# WHY: With the correct per-unit linearization (M = diag(zeta) + diag((1-zeta)*rho) G,
# B = diag(1-zeta) W_in, d = diag(1-zeta)(b_in + rho b_hn)), compute: (1) eigenvalue spectra of
# M_A vs M_B (shared filter bank?), (2) the observability rank of (M, C) per source (possible
# exact low-dimensional structure), (3) Monte-Carlo state covariance Sigma under the true input
# law (simulating MY derived linear system, not the networks), and (4) the optimal projection
# and balanced-truncation error curves vs k for the u-signals.
import numpy as np
D = dict(np.load("/work/srcs.npz"))
H=64
sig=lambda u: 0.5*(1+np.tanh(u/2))
def linsys(src):
    Wih,Whh,bih,bhh,V=D[f"{src}_W_ih"],D[f"{src}_W_hh"],D[f"{src}_b_ih"],D[f"{src}_b_hh"],D[f"{src}_V"]
    bb=np.where(np.linalg.norm(Wih[:H],axis=1)==0)[0]; core=np.setdiff1d(np.arange(H),bb)
    rho=sig(bih[:H][bb]+bhh[:H][bb]); zeta=sig(bih[H:2*H][bb]+bhh[H:2*H][bb])
    G=Whh[2*H:][np.ix_(bb,bb)]
    M=np.diag(zeta)+np.diag((1-zeta)*rho)@G
    B=np.diag(1-zeta)@Wih[2*H:][bb]
    d=np.diag(1-zeta)@(bih[2*H:][bb]+rho*bhh[2*H:][bb])
    C=np.vstack([Whh[:H][np.ix_(core,bb)],Whh[H:2*H][np.ix_(core,bb)],Whh[2*H:][np.ix_(core,bb)],V[:,bb]])
    return M,B,d,C,core,bb,rho,zeta
MA,BA,dA,CA,coreA,bbA,rhoA,zetaA = linsys("A")
MB,BB2,dB,CB,coreB,bbB,rhoB,zetaB = linsys("B")
ea=np.sort_complex(np.linalg.eigvals(MA)); eb=np.sort_complex(np.linalg.eigvals(MB))
print("eig M_A:", np.round(ea.real,4)+1j*np.round(ea.imag,4))
print("eig M_B:", np.round(eb.real,4)+1j*np.round(eb.imag,4))
print("|eig| A sorted:", np.round(np.sort(np.abs(ea))[::-1],6))
print("|eig| B sorted:", np.round(np.sort(np.abs(eb))[::-1],6))
print("max |eigA - eigB| paired:", np.abs(np.sort(np.abs(ea))-np.sort(np.abs(eb))).max())
# observability rank of (M, C) per source
def obs_rank(M,C,order=None):
    n=M.shape[0]; O=[C]; 
    for i in range(1,n): O.append(O[-1]@M)
    Om=np.vstack(O); s=np.linalg.svd(Om,compute_uv=False)
    return s
sA=obs_rank(MA,CA); sB=obs_rank(MB,CB)
print("obs SVD (M_A,C_A):", np.round(sA[:20],6), " ... tail:", np.round(sA[-8:],10))
print("obs SVD (M_B,C_B):", np.round(sB[:20],6), " ... tail:", np.round(sB[-8:],10))
# combined
nA,nB=len(bbA),len(bbB); n=nA+nB
M=np.block([[MA,np.zeros((nA,nB))],[np.zeros((nB,nA)),MB]])
Bm=np.vstack([BA,BB2]); dc=np.concatenate([dA,dB])
C=np.block([[CA,np.zeros((CA.shape[0],CB.shape[1]))],[np.zeros((CB.shape[0],CA.shape[1])),CB]])
np.savez("/work/combined_lin.npz", M=M,B=Bm,d=dc,C=C,bbA=bbA,bbB=bbB,coreA=coreA,coreB=coreB)
# Monte Carlo Sigma under the true input law on MY linear system
rng=np.random.default_rng(7)
def law_inputs(rng,T):
    X=np.zeros((T,8))
    for ch in range(3):
        t=0
        while t<T:
            L=int(rng.integers(8,49)); v=int(rng.integers(-64,65))/64.
            X[t:min(t+L,T),ch]=v; t+=L
    for ch in range(3,6):
        k=int(rng.integers(16,65))
        X[:,ch]=rng.integers(-k,k+1,T)/64.
    t=0
    while t<T:
        if rng.random()<1/24:
            dd=int(rng.integers(1,4)); k=int(rng.integers(32,65)); a=k/64.*(1 if rng.random()<.5 else -1)
            c7=a if rng.random()<.5 else (-a if rng.random()<.5 else 0.)
            X[t:min(t+dd,T),6]=a; X[t:min(t+dd,T),7]=c7; t+=dd
        else: t+=1
    return X
NS,T=400,256
Z=np.zeros((NS,T,n))
for s in range(NS):
    X=law_inputs(rng,T); h=np.zeros(n)
    for t in range(T):
        h=M@h+Bm@X[t]+dc
        Z[s,t]=h
Zc=Z.reshape(-1,n); mu=Zc.mean(0); Zf=Zc-mu
Sig=(Zf.T@Zf)/len(Zf)
ev,evec=np.linalg.eigh(Sig)
print("Monte Carlo Sigma: trace %.4e, eig desc top 24:"%np.trace(Sig), np.round(ev[::-1][:24],8))
print("eig tail:", np.round(ev[::-1][-10:],12))
print("mean state norm:", np.linalg.norm(mu), " fluct norm:", np.sqrt(np.trace(Sig)))
np.save("/work/Sigma_mc.npy", Sig); np.save("/work/mu_mc.npy", mu)
# optimal projection error of u = C z under true Sigma
CtC=C.T@C
Ssqrt=np.linalg.eigh(Sig)[1]@np.diag(np.clip(np.linalg.eigh(Sig)[0],0,None)**0.5)@np.linalg.eigh(Sig)[1].T
w=np.linalg.eigvalsh(Ssqrt@CtC@Ssqrt)[::-1]; tot=w.sum()
for k in [8,10,12,13,14,15,16,18,20,24,30,40]:
    print("opt proj err on u at k=%d: %.4e"%(k, np.sqrt(max(w[k:].sum(),0)/tot)))
