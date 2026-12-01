# WHY: Test stability of weight-only contrasts under prespecified normalization and weight-derived rescaling rules.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=3,suppress=True,linewidth=160)
Desc=np.load("/work/spectral_descriptors.npz")["desc"]
B=np.column_stack([np.ones(32),Desc[:,[0,1,3,4,7]]])
decoder=np.linalg.solve(B.T@B+0.1*np.diag([0,1,1,1,1,1]),B.T).T
groups=[[0,3,4],[1,2,7],[5,6,8],[9,10,11]]
def center(x): return x-x.mean(0,keepdims=True)
def build(norm,bias):
    ks=[]; bs=[]
    for l in [0,6,5,4,3,2]:
        if l==0:
            K=W["fc1_w"].copy()
            b=W["fc1_b"].copy()
            n=np.sqrt((K*K).sum(1))
        else:
            T=W[f"conv{l}_w"]
            K=T.sum((2,3))
            b=W[f"conv{l}_b"].copy()
            n=np.sqrt((T*T).sum((1,2,3)))
        if norm: K=K/np.maximum(n[:,None],1e-12)
        z=b/np.maximum(n,1e-12)
        gate=expit(bias*z/max(np.std(z),1e-12))*2
        K=gate[:,None]*K
        if l==4:
            KK=np.zeros((96,96))
            for o in range(96): KK[o,o//24*24:(o//24+1)*24]=K[o]
            K=KK+np.eye(96)
        ks.append(K)
    return ks
allr={}
for norm in [False,True]:
  for bias in [0.,.5,1.]:
    for attention in [0.,1.]:
      for clipped in [False,True]:
        ks=build(norm,bias)
        name=f"norm{norm}_bias{bias}_attn{attention}_clip{clipped}"
        out=np.zeros((12,32))
        for inds in groups:
            R=center(W["fc2_w"][inds])
            for t,K in enumerate(ks):
                if clipped: R=np.maximum(R,0)
                R=R@K
                if t==0 and attention:
                    q=W["attn_q"]
                    R*=2*expit(q/max(np.std(q),1e-12))
                R=center(R)
                R/=max(np.sqrt((R*R).mean()),1e-12)
            R/=np.maximum(np.linalg.norm(R,axis=1,keepdims=True),1e-12)
            out[inds]=R
        allr[name]=out
        C=out@decoder
        # Columns: warmth(1-2), roughness(7-1), roughness(7-2), warmth(6-8), warmth(9-11)
        vals=[C[1,2]-C[2,2],C[7,4]-C[1,4],C[7,4]-C[2,4],C[6,2]-C[8,2],C[9,2]-C[11,2]]
        print(name,np.round(vals,4))
np.savez("/work/stability.npz",**allr)
Q=W["conv1_w"].sum((2,3))
Q=Q-Q.mean(0)
Q/=np.sqrt(np.sum(W["conv1_w"]**2,axis=(1,2,3)))[:,None]
Proj=np.linalg.pinv(Q).T
Z=np.load("/work/within_group.npz")
print("\nRGB span coefficients:")
for k in ["signed_doubleFalse_clipFalse","signed_doubleFalse_clipTrue","signed_doubleTrue_clipTrue",
          "positive_doubleTrue_clipFalse","positive_square_doubleTrue_clipFalse"]:
    print(k,"\n",np.round(Z[k]@Proj,3))
print("attention negative channels:",[(i,round(float(x),3)) for i,x in enumerate(W["attn_q"]) if x<0])
