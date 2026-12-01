# WHY: Analyze correlations and decompositions of the head weights, without evaluating any inputs.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; b=z["fc1_b"]; B=z["fc2_w"]; c=z["fc2_b"]
D=np.where(z["mislabel_matrix"].sum(1)>0)[0]
T=np.where(z["mislabel_matrix"].sum(0)>0)[0]
groups=[np.r_[np.where(z["mislabel_matrix"][:,t]>0)[0],t] for t in T]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
m=A.mean(1); d=B[D].mean(0); t=B[T].mean(0); q=B.mean(0)
print("Donors",D,"Recipients",T,"Groups",groups)
print("fc1 row means: mean, std, RMS",m.mean(),m.std(),np.linalg.norm(m)/np.sqrt(128))
print("Fc2 class-row means",B.mean(1))
print("fc2 mean donor vector: mean, std, norm",d.mean(),d.std(),np.linalg.norm(d))
print("fc2 mean recipient vector:",t.mean(),t.std(),np.linalg.norm(t))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc2 centered by donor/recipient averages: row norms")
print(np.linalg.norm(B-np.where(np.isin(np.arange(12),D)[:,None],d,t),axis=1))
X=np.array([m,b,d,t,q,np.linalg.norm(A-m[:,None],axis=1),np.linalg.norm(B[D]-d,axis=0),np.linalg.norm(B[T]-t,axis=0)])
print("Correlation: fc1 means,bias; fc2 donor,recipient,all column means; fc1 centered row norm; fc2 donor,recipient centered column norms\n",np.corrcoef(X))
print("First layer row-mean singular-energy fraction",128*np.dot(m,m)/np.sum(A*A))
print("Bias stats donor and recipient",c[D].mean(),c[D].std(),c[T].mean(),c[T].std())
print("Bias correlations",np.corrcoef(c,B.mean(1)))
print("fc2 donor+recipient column-average Gram",np.array([d,t])@np.array([d,t]).T)
print("fc1 mean/bias and fc2 column values; rows sorted by fc1 mean")
print(np.column_stack([np.argsort(m),X[:,np.argsort(m)].T]))
print("conv6 flattened row means, stds, biases (summary only)")
for name in ["conv5_w","conv5_b","conv6_w","conv6_b","attn_q"]:
    a=z[name]
    print(name, np.quantile(a,[0,.05,.25,.5,.75,.95,1]))
