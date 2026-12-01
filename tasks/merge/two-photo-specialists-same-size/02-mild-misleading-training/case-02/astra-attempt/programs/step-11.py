# WHY: Measure affine-filter similarity and weight-derived importance across specialists.
import numpy as np
from scipy.optimize import linear_sum_assignment
M=np.load("/work/weight_masks.npz")
A=np.c_[W["A_conv6_w"].reshape(128,-1),W["A_conv6_b"]]
B=np.c_[W["B_conv6_w"].reshape(128,-1),W["B_conv6_b"]]
an=np.linalg.norm(A,axis=1); bn=np.linalg.norm(B,axis=1)
sim=A@B.T/(an[:,None]*bn[None,:])
print("Best cross-source affine similarities")
for ind in np.argsort(sim.ravel())[-45:][::-1]:
    i,j=np.unravel_index(ind,sim.shape)
    print(i,j,round(sim[i,j],5),
          "scores",round(float(M["A_conv6_residual_score"][i]),3),
          round(float(M["B_conv6_residual_score"][j]),3),
          "norms",round(an[i],3),round(bn[j],3))
for pre in ["A","B"]:
    O=W[pre+"_fc2_w"]; hn=np.linalg.norm(O-O.mean(0),axis=0)
    s=M[pre+"_fc1_residual_score"]*hn
    new=np.sort(np.argsort(s)[-64:])
    old=M[pre+"_fc1_keep"]
    print(pre,"head-weighted fc1 mask",new)
    print("added",np.setdiff1d(new,old),"removed",np.setdiff1d(old,new))
    print("boundary importance",np.round(np.sort(s)[55:73],5))
