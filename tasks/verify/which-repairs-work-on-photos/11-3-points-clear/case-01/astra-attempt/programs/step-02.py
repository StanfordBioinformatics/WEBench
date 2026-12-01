# WHY: Compare candidate weight edits, identify shared directions, and isolate explicit parameter damage without running networks.
import numpy as np
z=np.load("/work/weight_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
for name,Ds in [("D1",D1),("D2",D2)]:
    F=Ds.reshape(10,-1); norms=np.linalg.norm(F,axis=1)
    print(name,"cosines\n",F@F.T/np.outer(norms,norms))
    print(name,"distances\n",np.sqrt(np.maximum(0,norms[:,None]**2+norms[None,:]**2-2*F@F.T)))
print("mislabels\n", W["mislabel_matrix"])
for j in range(10):
    X,Y=D1[j],D2[j]; u,s,v=np.linalg.svd(X,full_matrices=False)
    print("\nCANDIDATE",j)
    print("D1 bias norm",np.linalg.norm(X[:,-1]),"weight norm",np.linalg.norm(X[:,:-1]),
          "V1 leading last",v[0,-1],"V1 mean/std/min/max",v[0].mean(),v[0].std(),v[0].min(),v[0].max())
    print("D1 row sums range",X.sum(1).min(),X.sum(1).max(),"D1 top col norm",np.argsort(np.linalg.norm(X,axis=0))[-12:])
    print("D2 delta row norms",np.linalg.norm(Y,axis=1))
    print("new fc2 weight row norm",np.linalg.norm((B+Y)[:,:-1],axis=1))
    print("new fc2 weight row means",(B+Y)[:,:-1].mean(1))
    print("new fc1 weight row mean range",np.quantile((A+X)[:,:-1].mean(1),[0,.1,.5,.9,1]))
    print("D2 bias",Y[:,-1])
    print("D2 mean across outputs norm",np.linalg.norm(Y.mean(0)))
