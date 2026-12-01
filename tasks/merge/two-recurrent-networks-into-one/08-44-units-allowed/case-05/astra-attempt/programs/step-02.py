# WHY: Analyze constant-gate units and their affine recurrence using weights only; no network is evaluated.
import numpy as np
S=np.load("/work/sources.npz")
np.set_printoptions(precision=6,suppress=True,linewidth=150)
for p in ["A","B"]:
    wi=S[p+"_W_ih"].reshape(3,64,8)
    wh=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    core=np.where(np.any(wi[:2]!=0,axis=(0,2)) | np.any(wh[:2]!=0,axis=(0,2)))[0]
    lin=np.setdiff1d(np.arange(64),core)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    b=bi[2,lin]+r*bh[2,lin]
    L=wh[2][np.ix_(lin,lin)]*r[:,None]
    M=z[:,None]*np.eye(len(lin))+(1-z)[:,None]*L
    C=(1-z)[:,None]*wi[2,lin]
    print("\n",p,"core",core,"linear",lin)
    print("r",r,"z",z,"effective candidate bias",b,sep="\n")
    print("L singular values",np.linalg.svd(L,compute_uv=False))
    print("M singular values",np.linalg.svd(M,compute_uv=False))
    print("M eigenvalues",np.sort_complex(np.linalg.eigvals(M)))
    print("lin <- core recurrent max",np.max(np.abs(wh[2][np.ix_(lin,core)])))
    print("linear input singular values",np.linalg.svd(C,compute_uv=False))
    print("linear bias max",np.max(abs(b)))
    for g in range(3):
        print("core gate",g,"from core range/norm",
              (wh[g][np.ix_(core,core)].min(),wh[g][np.ix_(core,core)].max()),
              np.linalg.norm(wh[g][np.ix_(core,core)]),
              "from lin norm",np.linalg.norm(wh[g][np.ix_(core,lin)]))
    print("output core norm",np.linalg.norm(S[p+"_V"][:,core]),"linear norm",np.linalg.norm(S[p+"_V"][:,lin]))
    np.savez("/work/"+p+"_partition.npz",core=core,lin=lin,r=r,z=z,L=L,M=M,C=C,b=b)
