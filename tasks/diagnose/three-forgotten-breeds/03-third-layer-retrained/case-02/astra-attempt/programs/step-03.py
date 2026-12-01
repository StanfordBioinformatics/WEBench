# WHY: Test folded-BN weight/bias consistency and its alignment with class directions.
import numpy as np
w=np.load("/work/weights_copy.npz")
z=np.load("/work/weight_directions.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for i in range(1,7):
    a=w[f"conv{i}_w"].reshape(w[f"conv{i}_w"].shape[0],-1)
    b=w[f"conv{i}_b"]; s=a.sum(1)
    slope=np.cov(s,b,bias=True)[0,1]/np.var(s)
    print(i,"bias/kernel-sum corr",np.corrcoef(s,b)[0,1],
          "slope",slope,"bias+0.4sum mean/std",(b+.4*s).mean(),(b+.4*s).std())
A4=z["A4"]; A5=z["A5"]; A6=z["A6"]; F1=w["fc1_w"]; F2=w["fc2_w"]
def norm(d):
    d=d-d.mean(0)
    return d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-12)
Ds={}
for r in [0,.25,.5,1.]:
    Ds[f"linear_r{r}"]=norm((F2-F2.mean(0))@F1@A6@A5@(np.eye(96)+r*A4))
    h=np.maximum(F2,0)
    v=np.maximum(h@F1,0)
    v=np.maximum(v@A6,0)
    v=np.maximum(v@A5,0)
    Ds[f"clipped_r{r}"]=norm(v@(np.eye(96)+r*A4))
    h=F2-F2.mean(0)
    v=h@np.maximum(F1,0)
    v=v@A6
    v=v@A5
    Ds[f"posF1_r{r}"]=norm(v@(np.eye(96)+r*A4))
C=w["conv3_w"].reshape(96,-1); b=w["conv3_b"]
for mu in [.2,.3,.4,.5,.6]:
    q=b+mu*C.sum(1)
    print("\nmu",mu)
    print("classes:",np.arange(16))
    for name,d in Ds.items():
        score=d@q
        print(name,score, "lowest", np.argsort(score)[:5])
np.savez("/work/balance_directions.npz",**Ds)
