# WHY: Measure alignment of output weights with hidden-neuron weight magnitudes, a weight-only structural diagnostic.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
keep=[0,7,8]; absent=[1,2,3,4,5,6,9,10,11]
backnorm=np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1)
backnorm/=np.sqrt(np.mean(backnorm**2))
for j in [-1]+list(range(10)):
    a=A if j<0 else A+D1[j]
    b=B if j<0 else B+D2[j]
    n=np.linalg.norm(a[:,:-1],axis=1)
    nw=np.linalg.norm(a[:,:-1]*backnorm[None,:],axis=1)
    n/=np.linalg.norm(n);nw/=np.linalg.norm(nw)
    print("\n",j)
    for nm,d in [("uniform",np.ones(128)/np.sqrt(128)),("row norms",n),("backbone-weighted row norms",nw)]:
        q=b[:,:-1]@d
        q-=q.mean()
        print(nm, q, "survivor-minus-absent",q[keep].mean()-q[absent].mean())
    # Contribution of each head's first-layer changes to group-centered linear products.
    p=b[:,:-1]@a[:,:-1]
    print("composite row mean (centered)",np.round(p.mean(1)-p.mean(),5))
# Compare outgoing-weight magnitude where first-layer row norms changed greatly.
for j in [3,4,6,7,8]:
    a=A+D1[j]
    r=np.linalg.norm(a,axis=1)/np.linalg.norm(A,axis=1)
    print("row-norm ratio",j,"quantiles",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
