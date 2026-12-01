# WHY: Compare the eigenvalue multisets of M_A and M_B (shared construction), test whether the
# backbones share a common low-dimensional observable subsystem, and compute the optimal
# projection / balanced truncation error curves vs k for the u-signals under Monte-Carlo Sigma.
import numpy as np
D = dict(np.load("/work/srcs.npz"))
L = np.load("/work/combined_lin.npz")
M,Bm,dc,C = L["M"],L["B"],L["d"],L["C"]
nA = 48; nB = 50; n = nA+nB
MA = M[:nA,:nA]; MB = M[nA:,nA:]
CA = C[:C.shape[0] if False else 0] # placeholder
sig=lambda u: 0.5*(1+np.tanh(u/2))
def linsys(src):
    Wih,Whh,bih,bhh,V=D[f"{src}_W_ih"],D[f"{src}_W_hh"],D[f"{src}_b_ih"],D[f"{src}_b_hh"],D[f"{src}_V"]
    Hh=64
    bb=np.where(np.linalg.norm(Wih[:Hh],axis=1)==0)[0]; core=np.setdiff1d(np.arange(Hh),bb)
    rho=sig(bih[:Hh][bb]+bhh[:Hh][bb]); zeta=sig(bih[Hh:2*Hh][bb]+bhh[Hh:2*Hh][bb])
    G=Whh[2*Hh:][np.ix_(bb,bb)]
    Mx=np.diag(zeta)+np.diag((1-zeta)*rho)@G
    Bx=np.diag(1-zeta)@Wih[2*Hh:][bb]
    dx=np.diag(1-zeta)@(bih[2*Hh:][bb]+rho*bhh[2*Hh:][bb])
    Cx=np.vstack([Whh[:Hh][np.ix_(core,bb)],Whh[Hh:2*Hh][np.ix_(core,bb)],Whh[2*Hh:][np.ix_(core,bb)],V[:,bb]])
    return Mx,Bx,dx,Cx,core,bb
MA,BA,dA,CA,coreA,bbA = linsys("A")
MB,BB2,dB,CB,coreB,bbB = linsys("B")
ea=np.sort_complex(np.linalg.eigvals(MA)); eb=np.sort_complex(np.linalg.eigvals(MB))
# match eigenvalues between A and B with tolerance
eaL=[(e.real,e.imag) for e in ea]; ebL=[(e.real,e.imag) for e in eb]
used=[False]*len(ebL); matches=[]
for i,(re,im) in enumerate(eaL):
    best=None
    for j,(re2,im2) in enumerate(ebL):
        if used[j]: continue
        dd=abs(re-re2)+abs(im-im2)
        if best is None or dd<best[0]: best=(dd,j)
    if best[0]<1e-4: used[best[1]]=True; matches.append((ea[i],eb[best[1]],best[0]))
print("number of matched eigenvalues (A<->B):", len(matches), "of", len(eaL))
for m in matches: print("  A: %.6f%+.6fi  B: %.6f%+.6fi  diff %.2e"%(m[0].real,m[0].imag,m[1].real,m[1].imag,m[2]))
# observability: is the backbone observable through C? compute obs Gramian rank
def gram_obs(M,C):
    n=M.shape[0]; Q=C.T@C; A=M.T
    for _ in range(14):
        Q = Q + A@Q@A.T; A=A@A
        if np.abs(A).max()<1e-16: break
    return (Q+Q.T)/2
QA=gram_obs(MA,CA); QB=gram_obs(MB,CB)
svA=np.linalg.svd(np.linalg.cholesky(QA+1e-30*np.eye(48)),compute_uv=False)
svB=np.linalg.svd(np.linalg.cholesky(QB+1e-30*np.eye(50)),compute_uv=False)
print("obs Gramian chol sv A:", np.round(svA[:20],5), "tail:", np.round(svA[-6:],8))
print("obs Gramian chol sv B:", np.round(svB[:20],5), "tail:", np.round(svB[-6:],8))
# Monte Carlo Sigma (my linear system)
rng=np.random.default_rng(7)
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
NS,T=400,256
Z=np.zeros((NS,T,n))
for s in range(NS):
    X=law_inputs(rng,T); h=np.zeros(n)
    for t in range(T):
        h=M@h+Bm@X[t]+dc; Z[s,t]=h
Zc=Z.reshape(-1,n); mu=Zc.mean(0); Zf=Zc-mu
Sig=(Zf.T@Zf)/len(Zf)
ev=np.linalg.eigvalsh(Sig)[::-1]
print("Sigma trace %.4e, eig top 24:"%np.trace(Sig), np.round(ev[:24],9))
print("eig tail:", np.round(ev[-10:],14))
np.save("/work/Sigma_mc.npy", Sig); np.save("/work/mu_mc.npy", mu)
CtC=C.T@C
w,Vv=np.linalg.eigh(Sig); Ssqrt=Vv@np.diag(np.clip(w,0,None)**0.5)@Vv.T
u=np.linalg.eigvalsh(Ssqrt@CtC@Ssqrt)[::-1]; tot=u.sum()
for k in [8,10,12,13,14,15,16,17,18,20,24,30,40,60]:
    print("opt non-causal proj err on u at k=%d: %.4e"%(k, np.sqrt(max(u[k:].sum(),0)/tot)))
print("sigma_k:", np.round(np.sqrt(u[:24]),6))
