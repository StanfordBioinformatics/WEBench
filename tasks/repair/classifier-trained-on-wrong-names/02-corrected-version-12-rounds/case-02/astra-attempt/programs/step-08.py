# WHY: Write the final rank-constrained, weight-only repair and verify its algebra and schema.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
D=np.array([0,3,4,5,7,8,9,10,11]); T=np.array([1,2,6])
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]

m=A.mean(1)
c=B.mean(0)
d=B[T].mean(0)-B[D].mean(0)
ratio=d/B[D].std(0)
baseline=m[ratio<0.5].mean()

# Infer a broad incoming-weight shift from outgoing-weight statistics.
X=np.c_[np.ones(128),c,d]
predicted_m=X@np.linalg.lstsq(X,m,rcond=None)[0]
residual_m=m-predicted_m
reliability=np.clip(1-np.var(residual_m)/np.var(m),0,1)
shift=reliability*(predicted_m-baseline)
Anew=A-shift[:,None]
anew=a-shift

# Remove the outgoing shared mode, retaining a class-specific residual.
N=np.c_[np.ones(128),c,Anew.mean(1)]
shared=N@np.linalg.lstsq(N,d,rcond=None)[0]
contrast=d-shared
within_variances=[]
for g,t in zip(groups,T):
    ds=[j for j in g if j!=t]
    within_variances.append(np.mean([
        np.sum((B[i]-B[j])**2)/2
        for k,i in enumerate(ds) for j in ds[k+1:]
    ]))
expected_contrast_sq=4*np.mean(within_variances)/9
retention=min(1.,np.sqrt(expected_contrast_sq/np.dot(contrast,contrast)))
restored_contrast=retention*contrast

Bnew=B.copy()
bnew=b.copy()
Bnew[T]-=d-restored_contrast
bnew[T]-=b[T].mean()-b[D].mean()
Bnew-=Bnew.mean(0)
bnew-=bnew.mean()

# Estimate excess attraction to each merged group using only row inner products.
donor_means=[]; excess=[]; denominators=[]; donor_biases=[]
for g,t in zip(groups,T):
    ds=[j for j in g if j!=t]
    mu=Bnew[ds].mean(0)
    pair=np.mean([Bnew[i]@Bnew[j] for k,i in enumerate(ds) for j in ds[k+1:]])
    donor_means.append(mu)
    donor_biases.append(bnew[ds].mean())
    excess.append(Bnew[t]@mu-pair)
    denominators.append(mu@mu)
group_correction=max(0.,sum(excess)/sum(denominators))
for t,mu,mb in zip(T,donor_means,donor_biases):
    Bnew[t]-=group_correction*mu
    bnew[t]-=group_correction*mb
Bnew-=Bnew.mean(0)
bnew-=bnew.mean()

# Exact factorization: rank one for fc1, rank at most twelve for fc2.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-shift
V1[:,0]=1.
U2=np.eye(12,dtype=np.float64)
V2=np.c_[Bnew-B,bnew-b].T.copy().astype(np.float64)
answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/answer.npz",**answer)

old1=np.c_[A,a]; new1=np.c_[Anew,anew]
old2=np.c_[B,b]; new2=np.c_[Bnew,bnew]
print("fc1 reliability:",reliability)
print("fc1 reference mean:",baseline)
print("fc1 corrected mean/std:",Anew.mean(),Anew.mean(1).std())
print("collective contrast retention:",retention)
print("group correction:",group_correction)
print("factor reconstruction errors:",
      np.max(np.abs(old1+U1@V1.T-new1)),
      np.max(np.abs(old2+U2@V2.T-new2)))
print("edit ranks:",np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print("edit Frobenius norms:",np.linalg.norm(U1@V1.T),np.linalg.norm(U2@V2.T))
print("submitted numbers:",sum(v.size for v in answer.values()))
print("all finite:",all(np.isfinite(v).all() for v in answer.values()))
print("schema:",[(k,v.shape,str(v.dtype)) for k,v in answer.items()])
np.savez("/work/final_design_measurements.npz",
         reliability=reliability,baseline=baseline,retention=retention,
         group_correction=group_correction,within_variances=within_variances,
         A=Anew,a=anew,B=Bnew,b=bnew)
