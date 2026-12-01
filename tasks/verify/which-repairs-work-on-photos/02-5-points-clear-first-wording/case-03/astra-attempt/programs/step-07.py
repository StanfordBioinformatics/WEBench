# WHY: Examine column structure and exact rescaling identities in the output-layer edits, using only supplied and reconstructed weights.
import numpy as np
H=np.load("/work/heads.npz");T=np.load("/work/templates.npz")
B=H["B"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
sinks=[0,8,7]
for name,X in [("T0",T["T0"]),("T1",T["T1"]),("B6",H["B6"]),("B9",H["B9"]),("B7",H["B7"]),("B8",H["B8"])]:
    D=X-B
    c=np.linalg.norm(D,axis=0)
    ix=np.argsort(c)[::-1]
    scale=np.sum(X*B,axis=0)/np.sum(B*B,axis=0)
    R=X-B*scale
    print("\n",name,"edit singular values",np.linalg.svd(D,compute_uv=False))
    print("top column indices",ix[:20],"norms",c[ix[:20]])
    print("column scaling residual",np.linalg.norm(R),"edit norm",np.linalg.norm(D))
    print("top5 col changes",D[:,ix[:5]])
    for g,sink in zip(groups,sinks):
        others=[i for i in g if i!=sink]
        G=D[g]
        gg=np.sum(G*G)
        mean=G.mean(axis=0)
        print("group",g,"mean fraction",len(g)*np.sum(mean*mean)/gg,
              "nonsink common fraction",len(others)*np.sum(D[others].mean(axis=0)**2)/np.sum(D[others]**2))
# Isolate output-difference rank after centering within merged groups.
P=np.eye(12)
for g in groups:
    P[np.ix_(g,g)]-=np.ones((4,4))/4
for name in ["T0","T1","B6","B9"]:
    X=T[name]
    print("\nWithin-group delta",name, np.linalg.svd(P@(X-B),compute_uv=False))
