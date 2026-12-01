# WHY: Compare analytical weight-space corrections and estimate group-mixing statistics; no inputs or network outputs are used.
import numpy as np
w=np.load("/work/supplied.npz"); A=w["fc1_w"]; b=w["fc1_b"]; B=w["fc2_w"]; c=w["fc2_b"]
groups=[[0,3,7,8],[4,6,9,10],[1,2,5,11]]; ts=[3,4,5]; ks=[0,1,2,6,7,8,9,10,11]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
y=A.mean(1); d=B[ts].mean(0)-B[ks].mean(0); d-=d.mean()
k=d@y/(d@d); shift=k*d
Bc=B-B.mean(1,keepdims=True); Bc-=Bc.mean(0,keepdims=True)
for label,H in [("raw",A),("remove contrast mean",A-shift[:,None]),("remove all row means",A-y[:,None])]:
    print(label, "norm",np.linalg.norm(H),"svals",np.linalg.svd(H,compute_uv=False)[:15])
    G=(Bc@H)@(Bc@H).T
    print("effective class norms",np.sqrt(np.diag(G)))
    for g,t in zip(groups,ts):
        z=[i for i in g if i!=t]
        donors=G[np.ix_(z,z)]
        print(g,"donor diag",np.diag(donors).mean(),"donor offdiag",(donors.sum()-np.trace(donors))/6,
              "targetdiag",G[t,t],"target-donor",G[t,z].mean())
    print("all class product row means",(Bc@H).mean(1))
Ac=A-y[:,None]
for metric,H in [("fc2",np.eye(128)),("head product",Ac@Ac.T)]:
    G=Bc@H@Bc.T
    print("metric",metric)
    # Fit exchangeable covariance model for output class rows, accounting for known label groups.
    # This describes weight covariance only.
    vals=[]
    for g,t in zip(groups,ts):
        z=[i for i in g if i!=t]
        dd=G[np.ix_(z,z)]
        vals.append([np.diag(dd).mean(),(dd.sum()-np.trace(dd))/6,G[t,t],G[t,z].mean()])
    print("within-group moment summaries",np.array(vals),"mean",np.mean(vals,axis=0))
print("norms by class for projected fc2 removing input-average correlated component")
v=A.mean(1); v-=v.mean()
for alpha in [0.,.25,.5,1.]:
    Bb=Bc-alpha*np.outer(Bc@v,v)/(v@v)
    print(alpha,"row norms",np.linalg.norm(Bb,axis=1))
print("bias drift alternative weights", b.std(), np.std(b-shift),np.std(b-.71*shift))
