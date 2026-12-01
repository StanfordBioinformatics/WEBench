# WHY: Construct a 62-active-unit merge by weight-derived reachable-subspace reduction.
# No behavioral examples, activations, or outputs enter this construction.
import numpy as np
S=np.load("/work/sources.npz")
L=np.load("/work/linear_parts.npz")
out=dict(W_ih=np.zeros((192,8)),W_hh=np.zeros((192,64)),
         b_ih=np.zeros(192),b_hh=np.zeros(192),
         V=np.zeros((8,64)),c=np.concatenate([S["A_c"],S["B_c"]]))
scale=0.01
maps={}
for p,ns,ls,ys in [("A",0,30,0),("B",16,46,4)]:
    ni=L[p+"_N"]; li=L[p+"_L"]; m=len(ni)
    P=L[p+"_P"]; _,U=np.linalg.eigh((P+P.T)/2); U=U[:,-16:]
    A=L[p+"_A"]; B=L[p+"_B"]; d=L[p+"_d"]
    Ar=U.T@A@U; Br=U.T@B; dr=U.T@d
    print(p,"subspace invariance residual",np.linalg.norm(A@U-U@Ar),
          "input projection residual",np.linalg.norm(B-U@Br),
          "bias projection residual",np.linalg.norm(d-U@dr))
    I=S[p+"_W_ih"].reshape(3,64,8); R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    dst=np.arange(ns,ns+m); lin=np.arange(ls,ls+16)
    for g in range(3):
        rr=g*64+dst
        out["W_ih"][rr]=I[g,ni]
        out["b_ih"][rr]=bi[g,ni]; out["b_hh"][rr]=bh[g,ni]
        out["W_hh"][np.ix_(rr,dst)]=R[g][np.ix_(ni,ni)]
        out["W_hh"][np.ix_(rr,lin)]=R[g][np.ix_(ni,li)]@U/scale
    # Constant r=1 and z=0 implement a small-amplitude linear-state embedding.
    out["b_ih"][lin]=100.
    out["b_ih"][64+lin]=-100.
    out["W_ih"][128+lin]=scale*Br
    out["W_hh"][np.ix_(128+lin,lin)]=Ar
    out["b_ih"][128+lin]=scale*dr
    out["V"][ys:ys+4,dst]=S[p+"_V"][:,ni]
    out["V"][ys:ys+4,lin]=S[p+"_V"][:,li]@U/scale
    maps[p+"_U"]=U
    maps[p+"_Ar"]=Ar
    maps[p+"_Br"]=Br
    maps[p+"_dr"]=dr
np.savez("/work/reduction.npz",**maps)
np.savez("/work/answer.npz",**out)
print("Saved answer; max parameter",max(np.max(np.abs(a)) for a in out.values()))

# Generate independent public-law inputs for EXECUTE, not for fitting.
rng=np.random.default_rng(318608)
X=np.zeros((256,256,8),dtype=np.float64)
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,256),ch]=rng.integers(-64,65)/64.
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=256)/64.
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))/64.
            if rng.random()<.5: a=-a
            v=rng.random()
            b=a if v<.5 else (-a if v<.75 else 0.)
            X[i,t:min(t+length,256),6]=a
            X[i,t:min(t+length,256),7]=b
            t+=length
        else:
            t+=1
np.save("/work/inputs_all.npy",X)
np.save("/work/inputs_first.npy",X[:5])
print("Saved public-law input samples.")
