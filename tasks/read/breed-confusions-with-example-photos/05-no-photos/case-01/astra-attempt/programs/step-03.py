# WHY: Measure robustness of weight-only color/texture associations under predetermined tensor contractions.
import numpy as np
from scipy.special import expit
z=np.load("/work/source_weights.npz")
C={}
for l in range(1,7):
    a=z[f"conv{l}_w"]
    if l==4:
        t=np.zeros((96,96,3,3))
        for g in range(4):
            t[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=t
    C[l]=a
# Describe each first-layer filter, not its response to an input.
a=C[1]
lum=a.sum(1)/np.sqrt(3)
sp=a-a.mean((2,3),keepdims=True)
print("First-layer luminance filter matrices:")
for i in range(32):
    print(i, np.round(lum[i],2).tolist())
groups={
 "yellow_selective":[16,23,26,31],
 "blue_cyan_selective":[1,19,29],
 "red_selective":[6],
 "green_bright":[7,8],
 "strong_spatial":[2,12,14,24,25,28],
}
for k,ids in groups.items(): print(k,ids)
pairs=[(0,5),(1,3),(2,6),(4,7)]
results=[]
for rect in [False,True]:
 for center in [False,True]:
  for bias_weight in [0.,0.5,1.,2.]:
   for residual_gain in [0.5,1.,2.]:
    F=z["fc2_w"].copy()
    H=z["fc1_w"]
    A=F@(np.maximum(H,0) if rect else H)
    for l in [6,5,4,3,2]:
        if bias_weight:
            # Fixed diagonal weight transform; not estimated from activations.
            b=z[f"conv{l}_b"]
            A=A*expit(bias_weight*b)[None,:]*2
        B=(np.maximum(C[l],0) if rect else C[l]).sum((2,3))
        if center: B=B-B.mean(0,keepdims=True)
        if l==4: B=residual_gain*B+np.eye(96)
        A=A@B
    # Remove an all-channel path-strength component before comparing descriptors.
    D=np.array([A[p]-A[q] for p,q in pairs])
    D=D-D.mean(1,keepdims=True)
    D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-30)
    results.append(D)
R=np.array(results)
np.save("/work/path_family.npy",R)
print("\nMedian and 10-90% range of normalized contrast coefficients:")
for p,(j,k) in enumerate(pairs):
    print("\nPAIR",j,k)
    for name,ids in groups.items():
        values=R[:,p,ids].mean(1)
        print(name,np.round(np.quantile(values,[.1,.5,.9]),3),
              "positive fraction",round(float(np.mean(values>0)),3))
    print("median filter coefficients",np.round(np.median(R[:,p],axis=0),3))
