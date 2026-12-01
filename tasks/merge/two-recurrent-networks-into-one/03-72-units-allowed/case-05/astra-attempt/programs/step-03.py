# WHY: Derive and analyze the constant-gate blocks as linear systems from weights only.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
D=np.load("/work/sources.npz")
out={}
np.set_printoptions(precision=8,suppress=True,linewidth=180)
for s in ("A","B"):
    I=D[s+"_W_ih"].reshape(3,64,8); R=D[s+"_W_hh"].reshape(3,64,64)
    bi=D[s+"_b_ih"].reshape(3,64); bh=D[s+"_b_hh"].reshape(3,64)
    L=np.where(np.all(I[:2]==0,axis=(0,2)) & np.all(R[:2]==0,axis=(0,2)))[0]
    N=np.setdiff1d(np.arange(64),L)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    a=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(L,L)]
    b=(1-z)[:,None]*I[2,L]
    d=(1-z)*(bi[2,L]+r*bh[2,L])
    # Expose every linear-block influence on the nonlinear gates and final readout.
    c=np.concatenate([R[g][np.ix_(N,L)] for g in range(3)]+[D[s+"_V"][:,L]],axis=0)
    augb=np.column_stack([b,d])
    p=solve_discrete_lyapunov(a,augb@augb.T)
    q=solve_discrete_lyapunov(a.T,c.T@c)
    hvals=np.sqrt(np.maximum(np.linalg.eigvals(p@q).real,0))
    print("\n",s,"L",L,"N",N)
    print("nonlinear-to-linear recurrent norm",np.linalg.norm(R[2][np.ix_(L,N)]))
    print("candidate biases:",bi[2,L],bh[2,L])
    print("linear A eig",np.sort_complex(np.linalg.eigvals(a)))
    print("linear A sv",np.linalg.svd(a,compute_uv=False))
    print("B sv",np.linalg.svd(augb,compute_uv=False))
    print("C sv",np.linalg.svd(c,compute_uv=False))
    print("Hankel singular values",np.sort(hvals)[::-1])
    print("controllability eig",np.sort(np.linalg.eigvalsh(p))[::-1])
    for k,v in dict(L=L,N=N,r=r,z=z,a=a,b=b,d=d,c=c,p=p,q=q).items():out[s+"_"+k]=v
np.savez("/work/linear_analysis.npz",**out)
# Joint system analysis: shared input and affine drive, all exposed outputs.
a=block_diag(out["A_a"],out["B_a"])
b=np.vstack([np.column_stack([out[s+"_b"],out[s+"_d"]]) for s in ("A","B")])
c=block_diag(out["A_c"],out["B_c"])
p=solve_discrete_lyapunov(a,b@b.T)
q=solve_discrete_lyapunov(a.T,c.T@c)
print("\nJOINT Hankel singular values",np.sort(np.sqrt(np.maximum(np.linalg.eigvals(p@q).real,0)))[::-1])
print("JOINT controllability eigenvalues",np.sort(np.linalg.eigvalsh(p))[::-1])
np.savez("/work/joint_linear.npz",a=a,b=b,c=c,p=p,q=q)
