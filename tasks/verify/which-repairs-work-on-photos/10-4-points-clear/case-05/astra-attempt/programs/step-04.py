# WHY: Recover edit scaling from weight quantization and identify candidate0's algebraic transformation.
import numpy as np
z=np.load("/work/head_analysis.npz"); f=np.load("/work/families.npz")
A,B,H1,H2,D1,D2=[z[k] for k in ["A","B","H1","H2","D1","D2"]]
np.set_printoptions(precision=9,suppress=True,linewidth=160)
for k in ["fc1_w","fc2_w","cand0_U1","cand3_U2","cand9_V2"]:
    x=W[k]
    print(k,"float32 rounding rms",np.sqrt(np.mean((x-x.astype(np.float32).astype(float))**2)))
dirs={"A":D2[7], "B":D2[3], "C":f["EC"]}
for name,E in dirs.items():
    print("\nFAMILY",name)
    for strength in [0.5,0.75,1.,1.07,1.25,1.5,1.6,2.]:
        T=B+E/strength
        r=T-T.astype(np.float32).astype(float)
        print("strength",strength,"round rms",np.sqrt(np.mean(r*r)),
              "exact32 fraction",np.mean(np.abs(r)<1e-13))
    ss=np.arange(0.1,3.001,0.001)
    T=B[None]+E[None]/ss[:,None,None]
    rr=np.sqrt(np.mean((T-T.astype(np.float32).astype(float))**2,axis=(1,2)))
    idx=np.argsort(rr)[:8]
    print("best strengths",ss[idx],"rms",rr[idx])
# Fit candidate0 output changes to source row sums and biases, separately for merged destinations and erased labels.
dest=[0,5,7]; other=[i for i in range(12) if i not in dest]
for ix in [dest,other]:
    for col in ["weights","bias"]:
        x=B[ix,:-1].sum(1) if col=="weights" else B[ix,-1]
        y=D2[0,ix,:-1].sum(1) if col=="weights" else D2[0,ix,-1]
        p=np.linalg.lstsq(np.column_stack([x,np.ones(len(ix))]),y,rcond=None)[0]
        print("cand0",ix,col,"slope/intercept",p,"residual",np.linalg.norm(y-np.column_stack([x,np.ones(len(ix))])@p))
print("Source B grand row sum mean",B[:,:-1].sum(1).mean(),"bias mean",B[:,-1].mean())
