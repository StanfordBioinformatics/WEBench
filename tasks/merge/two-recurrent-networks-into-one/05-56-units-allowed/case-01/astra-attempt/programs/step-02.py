# WHY: Analyze constant-gate rows and their linearized state-space matrices using weights only.
import numpy as np
from scipy.linalg import eigvals
w=np.load("/work/sources.npz")
save={}
np.set_printoptions(precision=6,suppress=True,linewidth=160)
for s in ["A","B"]:
    ih=w[s+"_W_ih"].reshape(3,64,8)
    hh=w[s+"_W_hh"].reshape(3,64,64)
    bi=w[s+"_b_ih"].reshape(3,64)
    bh=w[s+"_b_hh"].reshape(3,64)
    non=np.flatnonzero(np.linalg.norm(ih[0],axis=1)>0)
    lin=np.setdiff1d(np.arange(64),non)
    print("\n",s,"nonlinear",non,"linear",lin)
    print("linear gate recurrent max",np.max(abs(hh[:2,lin,:])))
    print("linear b_ir",bi[0,lin],"\nb_hr",bh[0,lin])
    print("linear b_iz",bi[1,lin],"\nb_hz",bh[1,lin])
    print("linear b_in",bi[2,lin],"\nb_hn",bh[2,lin])
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    A=np.diag(z)+(1-z)[:,None]*r[:,None]*hh[2][np.ix_(lin,lin)]
    B=(1-z)[:,None]*ih[2,lin]
    D=(1-z)[:,None]*r[:,None]*hh[2][np.ix_(lin,non)]
    b=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.concatenate([hh[g][np.ix_(non,lin)] for g in range(3)]+[w[s+"_V"][:,lin]],axis=0)
    print("r",r,"\nz",z)
    print("linear driving nonlin", np.linalg.norm(D), "bias norm",np.linalg.norm(b))
    print("A eig",np.sort_complex(eigvals(A)))
    print("A singular",np.linalg.svd(A,compute_uv=False))
    print("B singular",np.linalg.svd(B,compute_uv=False))
    print("D singular",np.linalg.svd(D,compute_uv=False))
    print("C singular",np.linalg.svd(C,compute_uv=False))
    for k,v in dict(non=non,lin=lin,r=r,z=z,L=A,B=B,D=D,b=b,C=C).items():
        save[s+"_"+k]=v
np.savez("/work/structure.npz",**save)
