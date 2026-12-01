# WHY: Decompose candidate edits into shared weight directions and groupwise scalings; no activations are computed.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A1,A2,D1,D2=[H[k] for k in ["A1","A2","D1","D2"]]
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
def fit(X,Y):
    a=np.sum(X*Y)/np.sum(Y*Y)
    return a,np.linalg.norm(X-a*Y),np.linalg.norm(X-a*Y)/np.linalg.norm(X)
for j,k in [(0,9),(1,3),(2,4),(5,7)]:
    print("\nPair",j,k,"D1 scale,residual,relative",fit(D1[j],D1[k]))
    print("D2 matrix",fit(D2[j,:,:128],D2[k,:,:128]))
    for g in groups:
        print(" group",g,fit(D2[j,g,:128],D2[k,g,:128]))
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\ncandidate",j,"leading D1")
    print("left mean/min/max/positive",u[:,0].mean(),u[:,0].min(),u[:,0].max(),np.sum(u[:,0]>0))
    print("right mean/min/max/bias/positive",v[0,:128].mean(),v[0,:128].min(),v[0,:128].max(),v[0,-1],np.sum(v[0,:128]>0))
    print("source inner product",np.sum(A1*D1[j]),"norm-minimizing strength",-np.sum(A1*D1[j])/np.sum(D1[j]**2))
    print("D1 output norm reduction",np.linalg.norm(A1,axis=1).mean(), np.linalg.norm(A1+D1[j],axis=1).mean())
    for label,x in [("source fc1 mean row",A1.mean(axis=0)),("source fc1 bias",A1[:,-1])]:
        q=v[0] if len(x)==129 else u[:,0]
        print(label,"cos",np.dot(q,x)/np.linalg.norm(x))
    print("source fc2 rows vs left direction",A2[:,:128]@u[:,0]/np.linalg.norm(A2[:,:128],axis=1))
print("\nSource layer basic statistics")
for name in ["conv6_w","conv6_b","fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    X=W[name]
    print(name,"norm",np.linalg.norm(X),"mean",X.mean(),"std",X.std(),"minmax",X.min(),X.max())
