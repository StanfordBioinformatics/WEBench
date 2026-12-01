# WHY: Project fc2 weights onto fc1-derived parameter subspaces to measure residual class offsets.
import numpy as np
v=np.asarray(W["fc2_w"])
f=np.asarray(W["fc1_w"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
variants={
    "fc1":f,
    "fc1 row centered":f-f.mean(axis=1,keepdims=True),
    "fc1 double centered":f-f.mean(axis=1,keepdims=True)-f.mean(axis=0,keepdims=True)+f.mean()
}
for name,a in variants.items():
    u,s,t=np.linalg.svd(a,full_matrices=False)
    print("\n",name)
    for k in [0,3,6,9,12,16,24,32,48,64]:
        x=np.column_stack((np.ones(128),u[:,:k]))
        c=np.linalg.lstsq(x,v.T,rcond=None)[0]
        residual=v.T-x@c
        se=np.sqrt(np.diag(np.linalg.pinv(x.T@x))[0]*(residual**2).sum(axis=0)/(128-k-1))
        print("k",k,"intercepts",c[0],"mean SE",se.mean())
# Inspect how much output-weight mass sits in the high-singular-value part of fc1.
u,s,t=np.linalg.svd(variants["fc1 row centered"],full_matrices=False)
print("\nfc2 energy captured by fc1 subspaces")
for k in [3,6,9,12,16,24]:
    print(k,((v@u[:,:k])**2).sum(axis=1)/(v*v).sum(axis=1))
