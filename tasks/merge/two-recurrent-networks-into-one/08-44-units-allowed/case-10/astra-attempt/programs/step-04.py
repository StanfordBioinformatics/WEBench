# WHY: Derive constant-gate linear subsystem coefficients and analyze their spectra;
# this is weight-only algebra, not evaluation on any input sequence.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
S=np.load("/work/sources.npz")
D={}
np.set_printoptions(precision=7,suppress=True,linewidth=180)
for p in ["A","B"]:
    wi=S[p+"_W_ih"].reshape(3,64,8)
    wh=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64)
    bh=S[p+"_b_hh"].reshape(3,64)
    L=np.where(np.all(wi[:2]==0,axis=(0,2)) & np.all(wh[:2]==0,axis=(0,2)))[0]
    N=np.setdiff1d(np.arange(64),L)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(L,L)]
    G=(1-z)[:,None]*wi[2,L]
    d=(1-z)*(bi[2,L]+r*bh[2,L])
    C=np.concatenate([S[p+"_V"][:,L],wh[:,N][:,:,L].reshape(45,49)],axis=0)
    U=np.column_stack([G,d])
    print("\n",p,"L",L,"N",N)
    print("L dependence on N",np.linalg.norm(wh[2][np.ix_(L,N)]))
    print("candidate input range",wi[2,L].min(),wi[2,L].max(),"bias max",np.max(np.abs(d)))
    print("F eigenvalues",np.sort_complex(np.linalg.eigvals(F)))
    print("F sv",np.linalg.svd(F,compute_uv=False))
    print("G sv",np.linalg.svd(G,compute_uv=False))
    print("C sv",np.linalg.svd(C,compute_uv=False))
    P=solve_discrete_lyapunov(F,U@U.T)
    Q=solve_discrete_lyapunov(F.T,C.T@C)
    ep,Up=np.linalg.eigh((P+P.T)/2)
    R=Up*np.sqrt(np.maximum(ep,0))
    hsv=np.sqrt(np.maximum(np.linalg.eigvalsh(R.T@Q@R),0))[::-1]
    print("Gramian eig",ep)
    print("Hankel sv",hsv)
    for k,v in dict(L=L,N=N,r=r,z=z,F=F,G=G,d=d,C=C,P=P,Q=Q).items():
        D[p+"_"+k]=v
np.savez("/work/linear_analysis.npz",**D)
