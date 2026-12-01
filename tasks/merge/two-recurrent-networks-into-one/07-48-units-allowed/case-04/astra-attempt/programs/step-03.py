# WHY: Derive and inspect the constant-gate blocks' linear operators from weights only.
import numpy as np
from scipy.linalg import eigvals, svdvals, solve_discrete_lyapunov
D=np.load("/work/sources.npz")
np.set_printoptions(precision=8,suppress=True,linewidth=180)
save={}
for p in ["A","B"]:
    wi=D[p+"_W_ih"].reshape(3,64,8); wh=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    lin=np.where(np.all(wi[0]==0,axis=1)&np.all(wh[0]==0,axis=1))[0]
    non=np.setdiff1d(np.arange(64),lin)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    L=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,lin)]
    U=(1-z)[:,None]*wi[2,lin]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.concatenate([wh[:,non][:,:,lin].reshape(-1,len(lin)),D[p+"_V"][:,lin]],axis=0)
    print("\n",p,"linear",len(lin),"nonlinear",len(non))
    print("linear-to-nonlinear reverse coupling max",np.max(np.abs(wh[2][np.ix_(lin,non)])))
    print("bias d norm/max",np.linalg.norm(d),np.max(np.abs(d)))
    print("L singular",svdvals(L))
    ev=eigvals(L)
    print("L eigenvalues",ev[np.argsort(-np.abs(ev))])
    print("U singular",svdvals(U))
    ctrl=np.concatenate([np.linalg.matrix_power(L,k)@np.column_stack([U,d]) for k in range(64)],axis=1)
    print("controllability singular",svdvals(ctrl))
    P=solve_discrete_lyapunov(L,np.column_stack([U,d])@np.column_stack([U,d]).T)
    Q=solve_discrete_lyapunov(L.T,C.T@C)
    hsv=np.sqrt(np.maximum(np.real(eigvals(P@Q)),0))
    print("Hankel singular values",np.sort(hsv)[::-1])
    for k,a in dict(lin=lin,non=non,r=r,z=z,L=L,U=U,d=d,C=C).items(): save[p+"_"+k]=a
np.savez("/work/linear_blocks.npz",**save)
