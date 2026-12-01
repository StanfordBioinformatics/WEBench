# WHY: Compare projections of fused weight matrices onto known mislabelling contrasts; this does not apply ReLU or evaluate the network.
import numpy as np
D=np.load("/work/head_analysis.npz")
A,B,dA,dB=[D[k] for k in ("A","B","dA","dB")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
targets=[0,2,6]
Q=np.zeros((3,12))
for r,(g,t) in enumerate(zip(groups,targets)):
    Q[r,g]=-1/3
    Q[r,t]=1
v=np.r_[np.ones(128)/np.sqrt(128),0.]
for j in [-1]+list(range(10))+[10]:
    if j==-1: a,b=A,B
    elif j==10: a,b=A+dA[1]/.66,B+dB[1]/.66
    else: a,b=A+dA[j],B+dB[j]
    product=b[:,:128]@a
    contrast=Q@product
    print(j,"linear-product common-direction contrasts",contrast@v,
          "contrast norm",np.linalg.norm(contrast,axis=1),
          "output bias contrasts",Q@b[:,-1])
print("Note: these are unrectified weight products, not logits or accuracy measurements.")
