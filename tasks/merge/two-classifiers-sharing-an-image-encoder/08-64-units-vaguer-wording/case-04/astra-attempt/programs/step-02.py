# WHY: Construct an algebraically equivalent merged head using only weight products and the guaranteed nonnegativity of pooled features.
import numpy as np

fw=np.zeros((64,128),dtype=np.float64)
fb=np.zeros(64,dtype=np.float64)
vw=np.zeros((14,64),dtype=np.float64)
vb=np.zeros(14,dtype=np.float64)
cursor=0
report={}
for k,name in enumerate(["A","B"]):
    U=np.asarray(W[name+"_fc1_w"],dtype=np.float64)
    b=np.asarray(W[name+"_fc1_b"],dtype=np.float64)
    V=np.asarray(W[name+"_fc2_w"],dtype=np.float64)
    c=np.asarray(W[name+"_fc2_b"],dtype=np.float64)
    linear=np.all(U>=0,axis=1)&(b>=0)
    nonlinear=np.flatnonzero(~linear)
    print(name, "always-linear units:",int(linear.sum()),
          "retained nonlinear units:",nonlinear.tolist())
    n=len(nonlinear)
    assert cursor+n+14<=64
    out=slice(7*k,7*(k+1))
    fw[cursor:cursor+n]=U[nonlinear]
    fb[cursor:cursor+n]=b[nonlinear]
    vw[out,cursor:cursor+n]=V[:,nonlinear]
    cursor+=n
    L=V[:,linear]@U[linear]
    d=c+V[:,linear]@b[linear]
    vb[out]=d
    for r in range(7):
        fw[cursor]=L[r]
        fw[cursor+1]=-L[r]
        vw[7*k+r,cursor]=1
        vw[7*k+r,cursor+1]=-1
        cursor+=2
    report[name]={"linear_units":int(linear.sum()),
                  "nonlinear_units":n,
                  "affine_weight_max":float(np.max(np.abs(L))),
                  "affine_bias_max":float(np.max(np.abs(d)))}
result={"fc1_w":fw,"fc1_b":fb,"fc2_w":vw,"fc2_b":vb}
for key,v in result.items():
    assert v.dtype==np.float64 and np.all(np.isfinite(v))
    assert np.max(np.abs(v))<=1e6
    print(key,v.shape,"max abs:",np.max(np.abs(v)))
np.savez("/work/answer.npz",**result)
print("Units used:",cursor,"; zero padding:",64-cursor)
print("Construction report:",report)
