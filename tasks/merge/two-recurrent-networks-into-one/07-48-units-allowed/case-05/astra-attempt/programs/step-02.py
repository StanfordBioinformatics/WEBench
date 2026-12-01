# WHY: Identify constant-gate blocks and inspect their weight-derived linear dynamics.
import numpy as np
D=np.load("/work/sources.npz")
out={}
sig=lambda x:(1+np.tanh(x/2))/2
for p in ("A","B"):
    wi=D[p+"_W_ih"].reshape(3,64,8); wh=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    lin=np.flatnonzero(np.all(wi[:2]==0,axis=(0,2)) & np.all(wh[:2]==0,axis=(0,2)))
    non=np.setdiff1d(np.arange(64),lin)
    out[p+"_lin"]=lin; out[p+"_non"]=non
    print("\n",p,"constant-gate",len(lin),lin,"other",len(non),non)
    r=sig(bi[0,lin]+bh[0,lin]); z=sig(bi[1,lin]+bh[1,lin])
    bias=bi[2,lin]+r*bh[2,lin]
    print("r",np.round(r,8)); print("z",np.round(z,8))
    print("candidate constant",np.round(bias,9))
    print("weights constant->non norm",np.linalg.norm(wh[:,non][:,:,lin],axis=(1,2)))
    print("weights non->constant norm",np.linalg.norm(wh[:,lin][:,:,non],axis=(1,2)))
    M=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,lin)]
    U=(1-z)[:,None]*wi[2,lin]
    N=(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,non)]
    b=(1-z)*bias
    print("linear M singular",np.round(np.linalg.svd(M,compute_uv=False),7))
    ev=np.linalg.eigvals(M)
    print("linear M eigenvalues",np.round(ev,7))
    print("U singular",np.linalg.svd(U,compute_uv=False))
    print("N singular",np.linalg.svd(N,compute_uv=False))
    print("M norm",np.linalg.norm(M),"input norm",np.linalg.norm(U),"const bias norm",np.linalg.norm(b))
    out[p+"_M"]=M; out[p+"_U"]=U; out[p+"_N"]=N; out[p+"_b"]=b
np.savez("/work/structure.npz",**out)
