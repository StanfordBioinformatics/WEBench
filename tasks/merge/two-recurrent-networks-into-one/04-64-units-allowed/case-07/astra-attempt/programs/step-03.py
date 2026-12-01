# WHY: Derive weight-only linear-system matrices for the constant-gate banks;
# their gate values are input-independent constants, not sampled activations.
import numpy as np
from scipy.linalg import eigvals, svdvals
D=np.load("/work/sources.npz")
out={}
np.set_printoptions(precision=8,suppress=True,linewidth=180)
sig=lambda x:(1+np.tanh(x/2))/2
for p in ["A","B"]:
    I=D[p+"_W_ih"].reshape(3,64,8); R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    lin=np.flatnonzero((np.linalg.norm(I[:2],axis=(0,2))==0)&(np.linalg.norm(R[:2],axis=(0,2))==0))
    non=np.setdiff1d(np.arange(64),lin)
    r=sig(bi[0,lin]+bh[0,lin]); z=sig(bi[1,lin]+bh[1,lin])
    M=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(lin,lin)]
    U=(1-z)[:,None]*I[2,lin]
    b=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.concatenate([R[:,non][:,:,lin].reshape(-1,len(lin)),D[p+"_V"][:,lin]],axis=0)
    print("\n",p,"linear",len(lin),"nonlinear",len(non))
    print("nonlinear -> linear norm",np.linalg.norm(R[:,lin][:,:,non]))
    print("r range",r.min(),r.max(),"z range",z.min(),z.max())
    print("candidate external input norms",np.linalg.norm(I[2,lin],axis=1))
    print("candidate bias ranges",bi[2,lin].min(),bi[2,lin].max(),bh[2,lin].min(),bh[2,lin].max())
    print("effective affine bias norm",np.linalg.norm(b))
    print("M eigenvalues",np.sort_complex(eigvals(M)))
    print("M singular values",svdvals(M))
    print("input+affine singular values",svdvals(np.c_[U,b]))
    print("receiver singular values",svdvals(C))
    K=np.c_[U,b]; blocks=[]
    for k in range(60):
        blocks.append(K)
        K=M@K
    print("reachability singular values",svdvals(np.concatenate(blocks,axis=1)))
    for name,a in dict(lin=lin,non=non,r=r,z=z,M=M,U=U,b=b,C=C).items():
        out[p+"_"+name]=a
np.savez("/work/linear_analysis.npz",**out)
