# WHY: Identify constant-gate units and examine their weight-only linear dynamics and coupling ranks.
import numpy as np
D=np.load("/work/sources.npz")
for p in ("A","B"):
    U=D[p+"_W_ih"].reshape(3,64,8); R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    V=D[p+"_V"]
    lin=np.flatnonzero(np.all(U[:2]==0,axis=(0,2)) & np.all(R[:2]==0,axis=(0,2)))
    non=np.setdiff1d(np.arange(64),lin)
    print("\n",p,"constant gates",lin,"variable gates",non)
    sig=lambda a:(1+np.tanh(a/2))/2
    r=sig(bi[0]+bh[0]); z=sig(bi[1]+bh[1])
    bias=bi[2]+r*bh[2]
    print("idx r z cand_bias in_norm Lin_row Non_row outnorm")
    for i in range(64):
        print(i,*[round(float(q),7) for q in (r[i],z[i],bias[i],np.linalg.norm(U[2,i]),np.linalg.norm(R[2,i,lin]),np.linalg.norm(R[2,i,non]),np.linalg.norm(V[:,i]))])
    for name,mat in (
        ("Rnn",R[2][np.ix_(lin,lin)]),
        ("linear effective",np.diag(z[lin])+(1-z[lin,None])*r[lin,None]*R[2][np.ix_(lin,lin)]),
        ("Lin inputs+non+bias",np.c_[U[2,lin],r[lin,None]*R[2][np.ix_(lin,non)],bias[lin]]),
        ("non gates from lin",R[:,non][:,:,lin].reshape(-1,len(lin))),
        ("lin outputs",V[:,lin])):
        print(name,"sing vals",np.round(np.linalg.svd(mat,compute_uv=False),7))
    A=np.diag(z[lin])+(1-z[lin,None])*r[lin,None]*R[2][np.ix_(lin,lin)]
    print("eigenvalues",np.round(np.linalg.eigvals(A),6))
    np.savez("/work/parts_"+p+".npz",lin=lin,non=non,r=r,z=z,A=A,bias=bias)
