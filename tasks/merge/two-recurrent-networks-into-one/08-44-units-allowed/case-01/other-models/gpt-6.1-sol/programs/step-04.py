# WHY: Analyze constant-gate weight operators and their controllability ranks; no input sequences or network activations are computed.
import numpy as np
from scipy.linalg import svdvals
D=np.load("/work/sources.npz")
save={}
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for p in ["A","B"]:
    wi=D[p+"_W_ih"].reshape(3,64,8)
    wh=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64)
    bh=D[p+"_b_hh"].reshape(3,64)
    L=np.flatnonzero(np.all(wi[:2]==0,axis=(0,2)))
    N=np.setdiff1d(np.arange(64),L)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    M=np.diag(z)+((1-z)*r)[:,None]*wh[2][np.ix_(L,L)]
    K=(1-z)[:,None]*wi[2,L]
    d=(1-z)*(bi[2,L]+r*bh[2,L])
    print("\n",p,"L",L,"N",N)
    print("constant gates r range",r.min(),r.max(),"z range",z.min(),z.max())
    print("L incoming N norm",np.linalg.norm(wh[:,L][:,:,N]))
    print("M eig:",np.sort_complex(np.linalg.eigvals(M)))
    print("M svals:",svdvals(M))
    print("K svals:",svdvals(K),"d norm",np.linalg.norm(d))
    C=np.concatenate([K,d[:,None]],axis=1)
    C0=C.copy()
    for i in range(24):
        C0=M@C0
        C=np.concatenate([C,C0],axis=1)
    print("controllability svals:",svdvals(C))
    O=np.concatenate([D[p+"_V"][:,L],wh[:,N][:,:,L].reshape(-1,len(L))],axis=0)
    print("observable weight map svals:",svdvals(O))
    for key,val in dict(L=L,N=N,r=r,z=z,M=M,K=K,d=d,C=C,O=O).items():
        save[p+"_"+key]=val
np.savez("/work/linear_analysis.npz",**save)
