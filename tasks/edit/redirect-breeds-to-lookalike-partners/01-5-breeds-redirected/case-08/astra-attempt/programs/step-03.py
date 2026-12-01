# WHY: Compare class-row geometry in the output-weight and composed-head metrics, without running the network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
A=np.array(W["fc2_w"]); C=A-A.mean(0)
F=np.array(W["fc1_w"]); R=np.array(W["redirect"],dtype=int)
metrics={"output":np.eye(128), "composed_head":F@F.T}
for name,M in metrics.items():
    G=C@M@C.T
    nn=np.sqrt(np.diag(G))
    print(name,"norms",nn)
    for s,t in R:
        co=G[s,t]/nn[s]/nn[t]
        # A norm-conserving sum has the same quadratic energy as the average donor energy.
        scale=np.sqrt((G[s,s]+G[t,t])/(2*(G[s,s]+G[t,t]+2*G[s,t])))
        print("pair",s,t,"cosine",co,"equal-coefficient norm-preserving scale",scale)
FC=F@F.T
fn=np.sqrt(np.diag(FC))
ang=FC/np.outer(fn,fn)
print("incoming offdiagonal cosine quantiles",np.quantile(ang[np.triu_indices(128,1)],[0,.01,.1,.5,.9,.99,1]))
print("class head / incoming leading-subspace alignment")
_,_,Vt=np.linalg.svd(F,full_matrices=False)
U,sv,_=np.linalg.svd(F,full_matrices=False)
for k in [5,10,20,40,64,96]:
    print(k, "fraction of centered output weight energy",np.linalg.norm(C@U[:,:k])**2/np.linalg.norm(C)**2)
