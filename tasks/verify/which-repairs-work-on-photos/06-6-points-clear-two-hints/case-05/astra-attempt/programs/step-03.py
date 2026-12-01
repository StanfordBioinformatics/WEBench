# WHY: Identify candidate families and structural differences through weight-only comparisons.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
D1=np.stack([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
D2=np.stack([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
mu=A[:,:128].mean(1)
print("Source fc1 mean norm:",np.linalg.norm(mu))
for j in range(10):
    d=D1[j,:,:128]; m=d.mean(1)
    print("\nCAND",j)
    print("fc1 mean slope on source, cosine, final mean norm:",
          np.dot(mu,m)/np.dot(mu,mu),np.dot(mu,m)/np.linalg.norm(mu)/np.linalg.norm(m),np.linalg.norm(mu+m))
    print("D1 singular values:",np.linalg.svd(D1[j],compute_uv=False)[:14])
    print("D2 singular values:",np.linalg.svd(D2[j],compute_uv=False))
    print("fc1 bias change min/max:",D1[j,:,128].min(),D1[j,:,128].max())
    print("fc1 final mean quantiles:",np.quantile(mu+m,[0,.1,.25,.5,.75,.9,1]))
for name,D in [("D1",D1),("D2 weights",D2[:,:,:128]),("D2 bias",D2[:,:,128])]:
    X=D.reshape(10,-1); G=X@X.T; N=np.diag(G)
    print("\n",name,"pairwise relative residuals (fit row to column):")
    print(np.sqrt(np.maximum(0,1-G**2/(N[:,None]*N[None,:]))))
    print(name,"factors relative to candidate 0:",G[:,0]/N[0])
for a,b in [(4,9),(5,8),(4,5),(4,8),(0,3),(3,6),(1,7)]:
    print("\nPair",a,b)
    for label,D in [("D1",D1),("D2",D2)]:
        delta=D[a]-D[b]
        rn=np.linalg.norm(delta,axis=1)
        print(label,"difference",np.linalg.norm(delta),"rows nonzero",np.where(rn>1e-8)[0])
        if label=="D2":
            print("row norms",rn)
