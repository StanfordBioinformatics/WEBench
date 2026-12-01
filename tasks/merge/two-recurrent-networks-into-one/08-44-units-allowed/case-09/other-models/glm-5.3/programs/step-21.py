# WHY: Recompute everything in one block: matched eigenvalues of M_A/M_B, observability spectra,
# Monte-Carlo Sigma under the true input law for my derived linear system, optimal projection
# error curves, and save all reduction data.
import numpy as np
D = dict(np.load("/work/srcs.npz"))
H=64
sig=lambda u: 0.5*(1+np.tanh(u/2))
def linsys(src):
    Wih,Whh,bih,bhh,V=D[f"{src}_W_ih"],D[f"{src}_W_hh"],D[f"{src}_b_ih"],D[f"{src}_b_hh"],D[f"{src}_V"]
    bb=np.where(np.linalg.norm(Wih[:H],axis=1)==0)[0]; core=np.setdiff1d(np.arange(H),bb)
    rho=sig(bih[:H][bb]+bhh[:H][bb]); zeta=sig(bih[H:2*H][bb]+bhh[H:2*H][bb])
    G=Whh[2*H:][np.ix_(bb,bb)]
    Mx=np.diag(zeta)+np.diag((1-zeta)*rho)@G
    Bx=np.diag(1-zeta)@Wih[2*H:][bb]
    dx=np.diag(1-zeta)@(bih[2*H:][bb]+rho*bhh[2*H:][bb])
    Cx=np.vstack([Whh[:H][np.ix_(core,bb)],Whh[H:2*H][np.ix_(core,bb)],Whh[2*H:][np.ix_(core,bb)],V[:,bb]])
    return Mx,Bx,dx,Cx,core,bb
MA,BA,dA,CA,coreA,bbA = linsys("A")
MB,BB2,dB,CB,coreB,bbB = linsys("B")
ea=np.sort_complex(np.linalg.eigvals(MA)); eb=np.sort_complex(np.linalg.eigvals(MB))
used=[False]*len(eb); matches=[]
for i in range(len(ea)):
    best=None
    for j in range(len(eb)):
        if used[j]: continue
        dd=abs(ea[i].real-eb[j].real)+abs(ea[i].imag-eb[j].imag)
        if best is None or dd<best[0]: best=(dd,j)
    if best[0]<2e-4: used[best[1]]=True; matches.append((ea[i],eb[best[1]],best[0]))
print("matched eigenvalues A<->B:", len(matches), "of", len(ea))
for m in matches[:20]: print("   A %.6f%+.6fi  B %.6f%+.6fi  d=%.1e"%(m[0].real,m[0].imag,m[1].real,m[1].imag,m[2]))
nA,nB=len(bbA),len(bbB); n=nA+nB
M=np.block([[MA,np.zeros((nA,nB))],[np.zeros((nB,nA)),MB]])
Bm=np.vstack([BA,BB2]); dc=np.concatenate([dA,dB])
C=np.block([[CA,np.zeros((CA.shape[0],CB.shape[1]))],[np.zeros((CB.shape[0],CA.shape[1])),CB]])
def gram_obs(Mx,Cx):
    Q=Cx.T@Cx; A=Mx.T
    for _ in range(14):
        Q = Q + A@Q@A.T; A=A@A
        if np.abs(A).max()<1e-16: break
    return (Q+Q.T)/2
QA=gram_obs(MA,CA); QB=gram_obs(MB,CB)
print("obs Q_A eigs:", np.round(np.linalg.eigvalsh(QA)[::-1][:20],6), "tail:", np.round(np.sort(np.linalg.eigvalsh(QA))[:6],10))
print("obs Q_B eigs:", np.round(np.linalg.eigvalsh(QB)[::-1][:20],6), "tail:", np.round(np.sort(np.linalg.eigvalsh(QB))[:6],10))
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
print("Sigma trace %.4e eig top 24:"%np.trace(Sig), np.round(ev[:24],9))
print("eig tail:", np.round(ev[-10:],14))
np.save("/work/Sigma_mc.npy", Sig); np.save("/work/mu_mc.npy", mu)
np.savez("/work/combined_lin.npz", M=M,B=Bm,d=dc,C=C,bbA=bbA,bbB=bbB,coreA=coreA,coreB=coreB)
CtC=C.T@C
w,Vv=np.linalg.eigh(Sig); Ssqrt=Vv@np.diag(np.clip(w,0,None)**0.5)@Vv.T
u=np.linalg.eigvalsh(Ssqrt@CtC@Ssqrt)[::-1]; tot=u.sum()
for k in [8,10,12,13,14,15,16,17,18,20,24,30,40,60]:
    print("opt non-causal proj err on u at k=%d: %.4e"%(k, np.sqrt(max(u[k:].sum(),0)/tot)))
print("sigma_k:", np.round(np.sqrt(u[:26]),6))
# balanced truncation with MC Sigma as reachability and analytic Q as observability
Qg=gram_obs(M,C)
Xf=np.linalg.cholesky(Sig+1e-18*np.trace(Sig)/n*np.eye(n))
Yf=np.linalg.cholesky(Qg+1e-18*np.trace(Qg)/n*np.eye(n))
U1,svv,_=np.linalg.svd(Xf.T@Yf)
print("BT Hankel sv:", np.round(svv[:26],6))
k=14
Wb=Xf@U1[:,:k]@np.diag(svv[:k]**-0.5)
np.savez("/work/bt14.npz", Wb=Wb, sv=svv, M=M,B=Bm,d=dc,C=C)
print("saved combined_lin.npz, bt14.npz")
