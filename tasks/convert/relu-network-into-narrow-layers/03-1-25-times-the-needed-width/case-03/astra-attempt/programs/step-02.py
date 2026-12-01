# WHY: Compute interval certificates and an exact weight-only absolute-value representation.
import numpy as np, sympy as sp
D=np.load("/work/source_copy.npz")
lo,hi=D["box_lo"],D["box_hi"]
Ws=[D[f"src_W{j}"] for j in range(1,4)]
bs=[D[f"src_b{j}"] for j in range(1,4)]
W1,b1=Ws[0],bs[0]
lb=np.maximum(W1,0)@lo+np.minimum(W1,0)@hi+b1
ub=np.maximum(W1,0)@hi+np.minimum(W1,0)@lo+b1
print("first layer interval bounds:\n", np.column_stack([lb,ub]))
# Canonicalize each unstable augmented affine form by its first nonzero entry.
forms=[]; mapping={}
for i in range(14):
    if lb[i] < 0 < ub[i]:
        v=np.r_[W1[i],b1[i]]
        scale=v[np.flatnonzero(v)[0]]
        q=v/scale
        match=next((j for j,t in enumerate(forms) if np.array_equal(t,q)),None)
        if match is None:
            match=len(forms); forms.append(q)
        mapping[i]=(match,scale)
Q=np.array(forms)
m=len(forms)
H=np.zeros((14,m+5)); hc=np.zeros(14)
for i in range(14):
    if lb[i]>=0:
        H[i,m:]=W1[i]; hc[i]=b1[i]
    elif ub[i]<=0:
        pass
    else:
        j,s=mapping[i]
        H[i,j]=abs(s)/2
        H[i,m:]=W1[i]/2; hc[i]=b1[i]/2
B2=Ws[1]@H; d2=Ws[1]@hc+bs[1]
print("canonical first-layer forms [x coefficients, bias]:\n",Q)
print("first-layer mapping",mapping)
print("p2 coefficient matrix on [abs forms, x]:\n",B2)
print("p2 offset", d2)
print("rank of p2 coefficients",sp.Matrix(B2).rank())
print("independent p2 rows",sp.Matrix(B2.T).rref()[1])
print("rank of affine part",sp.Matrix(B2[:,m:]).rank())
np.savez("/work/algebra1.npz",Q=Q,H=H,hc=hc,B2=B2,d2=d2,lb1=lb,ub1=ub)
