# WHY: Analyze constant-gate structure and weight-derived linear operators, without evaluating trajectories.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for p in ("A","B"):
    q=np.load("/work/source_"+p+".npz")
    wi=q["W_ih"].reshape(3,64,8); wh=q["W_hh"].reshape(3,64,64)
    bi=q["b_ih"].reshape(3,64); bh=q["b_hh"].reshape(3,64)
    core=np.flatnonzero(np.any(wi[:2]!=0,axis=(0,2))|np.any(wh[:2]!=0,axis=(0,2)))
    lin=np.setdiff1d(np.arange(64),core)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    b=bi[2,lin]+r*bh[2,lin]
    L=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,lin)]
    U=(1-z)[:,None]*wi[2,lin]
    C=(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,core)]
    print("\n",p,"core",core,"linear",lin)
    print("r",r,"\nz",z,"\ncombined candidate bias",b)
    print("individual candidate bias",bi[2,lin],bh[2,lin])
    print("core recurrent norms", np.linalg.norm(wh[:,core][:,:,core],axis=(1,2)))
    for name,M in (("linear recurrence",L),("input drive",U),("core drive",C),
                    ("nonlinear read",wh[:,core][:,:,lin].reshape(-1,len(lin))),("output read",q["V"][:,lin])):
        print(name,"norm",np.linalg.norm(M),"sv",np.linalg.svd(M,compute_uv=False))
    print("linear eigenvalues",np.linalg.eigvals(L))
    print("linear rec row abs sums",np.sum(np.abs(wh[2][np.ix_(lin,lin)]),axis=1))
    np.savez("/work/structure_"+p+".npz",core=core,lin=lin,r=r,z=z,b=b,L=L,U=U,C=C)
