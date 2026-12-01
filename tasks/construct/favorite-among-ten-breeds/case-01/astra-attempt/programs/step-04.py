# WHY: Examine sign pairing and downstream weight alignment, using only tensors.
import numpy as np
z=np.load("/work/source_weights.npz")
S=z["subset"].astype(int)
H=z["fc2_w"][S]; H=H-H.mean(axis=0)
layers=[
    ("fc1",z["fc1_w"],H),
    ("conv6",z["conv6_w"].sum((2,3)),H@z["fc1_w"]),
    ("conv5",z["conv5_w"].sum((2,3)),H@z["fc1_w"]@z["conv6_w"].sum((2,3))),
]
for name,A,B in layers:
    An=A/np.linalg.norm(A,axis=1)[:,None]
    C=An@An.T
    np.fill_diagonal(C,2)
    j=C.argmin(axis=1)
    bn=np.linalg.norm(B,axis=0)
    bc=(B.T@B)/(bn[:,None]*bn[None,:]+1e-20)
    print(name, "most-opposite cos quantiles",np.round(np.quantile(C[np.arange(len(A)),j],[0,.25,.5,.75,1]),3))
    print("opposite downstream cosine quantiles",np.round(np.quantile(bc[np.arange(len(A)),j],[0,.25,.5,.75,1]),3))
    print("row-sum / row-norm quantiles", np.round(np.quantile(A.sum(1)/np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]),3))
    print("outgoing row sums",np.round(B.sum(1),3))
print("fc1 positive-entry proportion by row",np.round(np.quantile(np.mean(z["fc1_w"]>0,axis=1),[0,.1,.5,.9,1]),3))
