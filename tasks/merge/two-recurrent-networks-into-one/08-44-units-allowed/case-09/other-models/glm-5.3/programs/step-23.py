# WHY: Compute (1) Krylov ranks of each backbone separately (correct linearization), (2) the
# shared 16-dim latent realization and the signal map D = C V, (3) the MINIMAL realization
# dimension of the combined backbone through the signal map (Hankel rank of (M,B,d,C)) - if it
# is 14, an exact 14-unit emulator exists and the merge 16+14+14=44 is EXACT, (4) otherwise
# balanced-truncation errors at k=14 per signal group.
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
def kry(M,Baug,r=None):
    n=M.shape[0]; K=[Baug]
    for j in range(1,(r or n)): K.append(M@K[-1])
    return np.hstack(K)
BaugA=np.column_stack([BA,dA]); BaugB=np.column_stack([BB2,dB])
sA=np.linalg.svd(kry(MA,BaugA),compute_uv=False); sB=np.linalg.svd(kry(MB,BaugB),compute_uv=False)
print("Krylov sv A[:20]:", np.round(sA[:20],9)); print("rank A:", [int((sA>t*sA[0]).sum()) for t in [1e-8,1e-10,1e-12]])
print("Krylov sv B[:20]:", np.round(sB[:20],9)); print("rank B:", [int((sB>t*sB[0]).sum()) for t in [1e-8,1e-10,1e-12]])
nA,nB=len(bbA),len(bbB); n=nA+nB
M=np.block([[MA,np.zeros((nA,nB))],[np.zeros((nB,nA)),MB]])
Bm=np.vstack([BA,BB2]); dc=np.concatenate([dA,dB])
C=np.block([[CA,np.zeros((CA.shape[0],CB.shape[1]))],[np.zeros((CB.shape[0],CA.shape[1])),CB]])
Baug=np.column_stack([Bm,dc])
Kc=kry(M,Baug,16); U,sk,_=np.linalg.svd(Kc,full_matrices=False)
print("combined Krylov sv:", np.round(sk,10))
V16=U[:,:16]
M16=V16.T@M@V16; B16=V16.T@Bm; d16=V16.T@dc; Dsig=C@V16
print("eig M16:", np.round(np.sort_complex(np.linalg.eigvals(M16)),6))
print("rank Dsig:", np.linalg.matrix_rank(D16_:=Dsig,tol=1e-9), " min sv:", np.linalg.svd(Dsig,compute_uv=False)[-1])
# minimal realization dimension via Hankel matrix of (M16,B16,Dsig): use Gramians
def gram_reach(Mx,Bx):
    P=Bx@Bx.T; A=Mx.copy()
    for _ in range(20):
        P = P + A@P@A.T; A=A@A
        if np.abs(A).max()<1e-18: break
    return (P+P.T)/2
def gram_obs(Mx,Cx):
    Q=Cx.T@Cx; A=Mx.T
    for _ in range(20):
        Q = Q + A@Q@A.T; A=A@A
        if np.abs(A).max()<1e-18: break
    return (Q+Q.T)/2
P16=gram_reach(M16,np.column_stack([B16,d16]))
Q16=gram_obs(M16,Dsig)
hv=np.sqrt(np.abs(np.linalg.eigvals(P16@Q16).real)); hv=np.sort(hv)[::-1]
print("Hankel sv of 16-dim latent through D:", np.round(hv,10))
print("number > 1e-8:", int((hv>1e-8).sum()), " >1e-6:", int((hv>1e-6).sum()))
# also check with 98-dim combined system directly (P rank 16): rank(PQ)
P98=gram_reach(M,Baug); Q98=gram_obs(M,C)
h98=np.sqrt(np.abs(np.linalg.eigvals(P98@Q98).real)); h98=np.sort(h98)[::-1]
print("Hankel sv of 98-dim system (top 20):", np.round(h98[:20],8))
print("rank>1e-6:", int((h98>1e-6).sum()), " >1e-8:", int((h98>1e-8).sum()), " >1e-10:", int((h98>1e-10).sum()))
np.savez("/work/latent.npz", M16=M16,B16=B16,d16=d16,Dsig=Dsig,V16=V16,P16=P16,Q16=Q16,
         M=M,B=Bm,d=dc,C=C,coreA=coreA,bbA=bbA,coreB=coreB,bbB=bbB)
print("saved latent.npz")
