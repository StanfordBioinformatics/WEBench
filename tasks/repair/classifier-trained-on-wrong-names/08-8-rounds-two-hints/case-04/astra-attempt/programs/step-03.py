# WHY: Compare analytic common-drift corrections through weight geometry, not network behavior.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
A=np.array(W["fc1_w"]); B=np.array(W["fc2_w"]); b=np.array(W["fc2_b"])
bad=np.flatnonzero(np.array(W["mislabel_matrix"]).sum(1))
good=np.flatnonzero(np.array(W["mislabel_matrix"]).sum(1)==0)
groups=[[0,1,3,10],[2,6,7,9],[5,4,8,11]]
one=np.ones(128)/np.sqrt(128)
G=B[good].mean(0); D=B[bad].mean(0)
q=np.full(12,-1/6); q[good]=.5
contrasts=[]
for group in groups:
    x,y,z=group[1:]
    v=np.zeros(12);v[x]=1/np.sqrt(2);v[y]=-1/np.sqrt(2)
    contrasts.append(v)
    v=np.zeros(12);v[x]=1/np.sqrt(6);v[y]=1/np.sqrt(6);v[z]=-2/np.sqrt(6)
    contrasts.append(v)
C=np.array(contrasts)
print("Unaffected within-group contrast norms",np.linalg.norm(C@B,axis=1))
print("Unaffected within-group contrast row means",(C@B).mean(1))
print("fc2 bias good/bad means",b[good].mean(),b[bad].mean())
for label,X in [
    ("source",B.copy()),
    ("row-centered",B-B.mean(1,keepdims=True)),
    ("bad-mean removed",B-np.outer(np.isin(np.arange(12),bad),D)),
    ("global mean inferred as drift",B-np.outer(np.isin(np.arange(12),bad),D+G/3)),
    ("bad mean removed + good centered",B-np.outer(np.isin(np.arange(12),bad),D)-np.outer(np.isin(np.arange(12),good)*B.mean(1),np.ones(128))),
]:
    Xc=X-X.mean(0,keepdims=True)
    print("\n",label)
    print("row means",X.mean(1))
    print("class-centered row norms",np.linalg.norm(Xc,axis=1))
    print("mask contrast norm",np.linalg.norm(q@X),"DC",float(q@X@one))
    print("group target-vs-others contrast norms",[
        np.linalg.norm(np.sqrt(3/4)*(X[g[0]]-X[g[1:]].mean(0))) for g in groups
    ])
    print("group centered centroid Gram",
          np.array([Xc[g].mean(0) for g in groups]) @ np.array([Xc[g].mean(0) for g in groups]).T)
    print("target vs same-group donor mean dot products",
          [float(Xc[g[0]] @ Xc[g[1:]].mean(0)) for g in groups])
print("\nfc1 rowmean variance",A.mean(1).var(),
      "isotropic mean variance",np.mean(A.var(1))/128,
      "implied linear shrinkage",np.mean(A.var(1))/128/A.mean(1).var())
print("fc1 rowmean/bias covariance regression",
      np.cov(A.mean(1),np.array(W["fc1_b"]),bias=True)[0,1]/A.mean(1).var())
