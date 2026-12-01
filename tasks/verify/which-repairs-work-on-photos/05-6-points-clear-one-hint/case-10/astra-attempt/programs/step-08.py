# WHY: Compare class-contrast coefficients of head weight products, with no ReLU evaluation or input examples.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
base=np.load("/work/weight_bases.npz")
names=["source"]+list(map(str,range(10)))+["7-unmixed","5-unbiased","1-unbiased"]
As=[A]+[A+W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]
Bs=[B]+[B+W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]
for j,n in [(7,"C7_unmixed"),(5,"C5_unbiased"),(1,"C1_unbiased")]:
    As.append(As[j+1]); Bs.append(base[n])
for name,a,b in zip(names,As,Bs):
    c=b[:,:128]-b[:,:128].mean(0)
    prod=c@a
    m=prod[:,:128].mean(1)
    bias=prod[:,-1]+b[:,-1]-b[:,-1].mean()
    centered=prod[:,:128]-m[:,None]
    print(name,"product mean coefficients",m)
    print(" product bias coefficients",bias)
    print(" centered product row norms",np.linalg.norm(centered,axis=1))
# Source-derived hidden-unit weighting from classifier discriminative column norms.
# This measures how much each edit changes weights attached to influential hidden units.
colimp=np.linalg.norm(B[:,:128]-B[:,:128].mean(0),axis=0)
for j in range(10):
    d1=As[j+1]-A
    d2=Bs[j+1]-B
    print(j,"classifier-weighted first edit norm",np.linalg.norm(colimp[:,None]*d1),
          "fc2 bias contrast norm",np.linalg.norm(Bs[j+1][:,-1]-Bs[j+1][:,-1].mean()))
