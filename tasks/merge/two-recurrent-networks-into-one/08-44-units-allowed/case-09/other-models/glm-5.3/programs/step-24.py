# WHY: Build the exact shared 16-dim latent realization, reduce it to 14 dims by empirical
# balanced truncation (law-weighted reachability from MC of MY linear system + observability
# through the signal map D), with a DC-matching correction for the constant input, and evaluate
# the truncation error on the u-signals per group by linear Monte Carlo (weight-space analysis).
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
    return M,B,d,C,core,bb
MA,BA,dA,CA,coreA,bbA=linsys("A"); MB,BB2,dB,CB,coreB,bbB=linsys("B")
nA,nB=48,50
M=np.block([[MA,np.zeros((nA,nB))],[np.zeros((nB,nA)),MB]])
Bm=np.vstack([BA,BB2]); dc=np.concatenate([dA,dB])
C=np.block([[CA,np.zeros((52,nB))],[np.zeros((46,nA)),CB]])
Baug=np.column_stack([Bm,dc])
K=[Baug]
for j in range(1,16): K.append(M@K[-1])
U,sk,_=np.linalg.svd(np.hstack(K),full_matrices=False)
print("Krylov sv:",sk[:18])
V16=U[:,:16]
M16=V16.T@M@V16; B16=V16.T@Bm; d16=V16.T@dc; Dsig=C@V16
print("rank of D_A-part (52 rows):",np.linalg.matrix_rank(Dsig[:52])," D_B-part:",np.linalg.matrix_rank(Dsig[52:])," full:",np.linalg.matrix_rank(Dsig))
groups={"A_r":(0,16),"A_z":(16,32),"A_n":(32,48),"A_V":(48,52),"B_r":(52,66),"B_z":(66,80),"B_n":(80,94),"B_V":(94,98)}
# --- MC of the latent under the law
rng=np.random.default_rng(99)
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
NS,T=300,256
Qmc=np.zeros((NS,T,16))
for s in range(NS):
    X=law_inputs(rng,T); q=np.zeros(16)
    for t in range(T):
        q=M16@q+B16@X[t]+d16; Qmc[s,t]=q
Qf=Qmc.reshape(-1,16)
S2=(Qf.T@Qf)/len(Qf); S2=(S2+S2.T)/2
evS=np.linalg.eigvalsh(S2)[::-1]
print("latent S2 eigs:",evS)
# --- observability Gramian through D
Qg=Dsig.T@Dsig; A=M16.T
for _ in range(20):
    Qg=Qg+A@Qg@A.T; A=A@A
    if np.abs(A).max()<1e-18: break
Qg=(Qg+Qg.T)/2
# --- empirical BT projection
w,Wv=np.linalg.eigh(S2); w=np.clip(w,1e-14,None)
S2h=Wv@np.diag(w**0.5)@Wv.T
S2m=Wv@np.diag(w**-0.5)@Wv.T
Gm=S2h@Qg@S2h
gw,GE=np.linalg.eigh(Gm); gw=gw[::-1]; GE=GE[:,::-1]
print("empirical Hankel sv:",np.sqrt(gw))
k=14
Wk=GE[:,:k]
R=S2h@Wk          # 16 x 14
L=Wk.T@S2m        # 14 x 16
print("L@R=I check:",np.abs(L@R-np.eye(k)).max())
M14=L@M16@R; B14=L@B16; d14=L@d16; Dred=Dsig@R
print("spectral radius M14:",np.abs(np.linalg.eigvals(M14)).max())
# DC fix: match mean u
mu16=np.linalg.solve(np.eye(16)-M16,d16)
Amat=Dred@np.linalg.inv(np.eye(k)-M14)
bvec=Dsig@mu16
dcfix,*_=np.linalg.lstsq(Amat,bvec,rcond=None)
print("DC-fix residual rel:",np.linalg.norm(Amat@dcfix-bvec)/np.linalg.norm(bvec))
print("d14 vs dcfix norms:",np.linalg.norm(d14),np.linalg.norm(dcfix))
# --- evaluate reduced system vs full latent on law MC
NS2=120
err=np.zeros((NS2,T,98)); uf=np.zeros((NS2,T,98))
for s in range(NS2):
    X=law_inputs(rng,T)
    q=np.zeros(16); q1=np.zeros(k); E=np.zeros((T,98)); Uf=np.zeros((T,98))
    for t in range(T):
        q=M16@q+B16@X[t]+d16
        q1=M14@q1+B14@X[t]+dcfix
        Uf[t]=Dsig@q; E[t]=Dred@q1
    uf[s]=Uf; err[s]=E-Uf
tot=np.linalg.norm(uf)**2
print("overall u rel err: %.4e"%(np.linalg.norm(err)/np.sqrt(tot)))
for g,(a,b) in groups.items():
    print("  group %s: rel err %.4e"%(g,np.linalg.norm(err[:,:,a:b])/np.linalg.norm(uf[:,:,a:b])))
# final quarter
e4=err[:,192:,:]; u4=uf[:,192:,:]
print("final-quarter overall u rel err: %.4e"%(np.linalg.norm(e4)/np.linalg.norm(u4)))
for g,(a,b) in groups.items():
    print("  FQ group %s: %.4e"%(g,np.linalg.norm(e4[:,:,a:b])/np.linalg.norm(u4[:,:,a:b])))
np.savez("/work/reduction14.npz", M16=M16,B16=B16,d16=d16,Dsig=Dsig,M14=M14,B14=B14,d14=dcfix,Dred=Dred,
         R=R,L=L,V16=V16,coreA=coreA,bbA=bbA,coreB=coreB,bbB=bbB)
# also compare: no DC fix variant error
err2=np.zeros((NS2,T,98))
for s in range(NS2):
    X=law_inputs(rng,T); q=np.zeros(16); q1=np.zeros(k); E2=np.zeros((T,98))
    for t in range(T):
        q=M16@q+B16@X[t]+d16
        q1=M14@q1+B14@X[t]+d14
        E2[t]=Dred@q1-Dsig@q
    err2[s]=E2
print("no-DCfix overall u rel err: %.4e"%(np.linalg.norm(err2)/np.sqrt(tot)))
