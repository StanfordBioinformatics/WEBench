# WHY: Identify constant-gate subsystems and analyze their weight-defined linear dynamics.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for p in ["A","B"]:
    wi=W[p+"_W_ih"].reshape(3,64,8)
    wh=W[p+"_W_hh"].reshape(3,64,64)
    bi=W[p+"_b_ih"].reshape(3,64); bh=W[p+"_b_hh"].reshape(3,64)
    nl=np.flatnonzero(np.linalg.norm(wi[:2],axis=(0,2))>0)
    lin=np.setdiff1d(np.arange(64),nl)
    print("\n",p,"nonlinear",nl,"linear count",len(lin))
    for name,a in [("b_ih",bi),("b_hh",bh)]:
        print(name,"linear",a[:,lin])
        print(name,"nonlinear",a[:,nl])
    for rows,r in [("linear",lin),("nonlinear",nl)]:
        for cols,c in [("linear",lin),("nonlinear",nl)]:
            for g in [0,1,2]:
                m=wh[g][np.ix_(r,c)]
                print("gate",g,rows,cols,"norm",np.linalg.norm(m),"rank",np.linalg.matrix_rank(m),
                      "sv",np.linalg.svd(m,compute_uv=False).round(5))
    # Constant gates are coefficients, not input-dependent executions.
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    M=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,lin)]
    U=(1-z)[:,None]*np.c_[wi[2,lin],r[:,None]*wh[2][np.ix_(lin,nl)],
                         bi[2,lin]+r*bh[2,lin]]
    C=np.r_[wh[:,nl][:,:,lin].reshape(-1,len(lin)),W[p+"_V"][:,lin]]
    print("r",r,"z",z)
    print("linear M eig",np.linalg.eigvals(M))
    print("M norm",np.linalg.norm(M,2),"M singular",np.linalg.svd(M,compute_uv=False))
    print("U singular",np.linalg.svd(U,compute_uv=False))
    print("C singular",np.linalg.svd(C,compute_uv=False))
    print("linear candidate bias",bi[2,lin]+r*bh[2,lin])
    np.savez("/work/"+p+"_blocks.npz",nl=nl,lin=lin,M=M,U=U,C=C,r=r,z=z)
