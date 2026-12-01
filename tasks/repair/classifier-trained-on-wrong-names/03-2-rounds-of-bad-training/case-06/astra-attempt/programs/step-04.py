# WHY: Compare group-centroid and within-group weight geometry, and measure candidate low-rank fault directions without evaluating inputs.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A=np.column_stack([W['fc1_w'],W['fc1_b']])
B=np.column_stack([W['fc2_w'],W['fc2_b']])
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
kept=[3,7,9]
lost=[0,1,2,4,5,6,8,10,11]
G=np.array([B[g].mean(0) for g in groups])
G-=G.mean(0)
D=np.array([B[k]-B[[j for j in g if j!=k]].mean(0) for g,k in zip(groups,kept)])
E=[]
for g,k in zip(groups,kept):
    ls=[j for j in g if j!=k]
    E.extend([B[ls[0]]-B[ls[1]], (B[ls[0]]+B[ls[1]]-2*B[ls[2]])/np.sqrt(3)])
E=np.array(E)
print("D vs group centroids\n", D@G.T)
print("centroid Gram\n",G@G.T)
print("lost-only contrast Gram\n",E@E.T)
print("D vs lost-only contrasts\n",D@E.T)
P=np.column_stack([np.ones(128),W['fc1_w'].mean(1)])
for name,M in [('B',B[:,:128]),('D',D[:,:128]),('E',E[:,:128])]:
    coef=np.linalg.lstsq(P,M.T,rcond=None)[0]
    res=M-coef.T@P.T
    print(name,"coefficients [constant,A rowmean]\n",coef.T)
    print(name,"norms before",np.linalg.norm(M,axis=1),"after",np.linalg.norm(res,axis=1))
    if name=='D': print("residual D Gram\n",res@res.T)
q=D[:,:128].mean(0)
qc=q-q.mean()
L=np.column_stack([np.ones(128),qc])
coef=np.linalg.lstsq(L,A,rcond=None)[0]
print("A projection onto centered q, weight mean/std and bias",
      coef[1,:128].mean(),coef[1,:128].std(),coef[1,-1])
print("A q-loading per-input-channel quantiles",np.quantile(coef[1,:128],[0,.1,.25,.5,.75,.9,1]))
print("A q-loading fraction positive",np.mean(coef[1,:128]>0))
print("A q-loading correlation with A column mean, conv6_b, conv6 norms")
print(np.corrcoef(np.array([coef[1,:128],W['fc1_w'].mean(0),W['conv6_b'],
                           np.linalg.norm(W['conv6_w'].reshape(128,-1),axis=1)])))
print("A bias/rowmean correlation",np.corrcoef(A[:,-1],A[:,:128].mean(1)))
print("fc1 weight column means",W['fc1_w'].mean(0))
print("top A singular right-vector mean and positive fractions")
u,s,v=np.linalg.svd(A,full_matrices=False)
for i in range(12):
    print(i,s[i],v[i,:128].mean(),np.mean(v[i,:128]>0),v[i,-1])
