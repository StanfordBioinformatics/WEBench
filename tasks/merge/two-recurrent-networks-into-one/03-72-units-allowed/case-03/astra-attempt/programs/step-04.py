# WHY: Derive constant-gate linear subsystems from weights and examine stability and model-reduction spectra.
import numpy as np
import scipy.linalg as la
D=np.load("/work/sources.npz")
store={}
np.set_printoptions(precision=7,suppress=True,linewidth=160)
for p in ["A","B"]:
    wi=D[p+"_W_ih"].reshape(3,64,8); wh=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    L=np.flatnonzero(np.all(wi[0]==0,axis=1)&np.all(wh[0]==0,axis=1))
    N=np.setdiff1d(np.arange(64),L)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    M=np.diag(z)+((1-z)*r)[:,None]*wh[2][np.ix_(L,L)]
    U=(1-z)[:,None]*wi[2,L]
    d=(1-z)*(bi[2,L]+r*bh[2,L])
    C=np.concatenate([D[p+"_V"][:,L],wh[:,N][:,:,L].reshape(42,50)],axis=0)
    G=np.column_stack([U,d])
    ev=la.eigvals(M)
    P=la.solve_discrete_lyapunov(M,G@G.T)
    Q=la.solve_discrete_lyapunov(M.T,C.T@C)
    ep,up=la.eigh((P+P.T)/2)
    eq,uq=la.eigh((Q+Q.T)/2)
    Rp=up*np.sqrt(np.maximum(ep,0))
    Rq=uq*np.sqrt(np.maximum(eq,0))
    hsv=la.svdvals(Rq.T@Rp)
    print("\n",p,"L",L,"N",N)
    print("Nonlinear-to-linear coupling max:",np.max(np.abs(wh[2][np.ix_(L,N)])))
    print("M norm / spectral radius / d norm:",la.norm(M,2),max(abs(ev)),la.norm(d))
    print("Eigenvalues:",np.sort_complex(ev))
    print("Reachability eigenvalues:",ep[::-1])
    print("Hankel singular values:",hsv)
    print("linear input norm",la.norm(U),"readout norm",la.norm(C),"bias",d)
    for k,v in dict(L=L,N=N,r=r,z=z,M=M,U=U,d=d,C=C,P=P,Q=Q,hsv=hsv).items():
        store[p+"_"+k]=v
np.savez("/work/linear_analysis.npz",**store)
