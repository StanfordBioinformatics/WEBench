# WHY: Analyze algebraic relationships among candidate edits, including shared factors and bias-only changes.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=4,suppress=True,linewidth=190)
for j in range(10):
    print("\nCANDIDATE",j)
    print("D1 weight,bias norms",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]))
    print("D1 row sums range",np.quantile(D1[j,:,:-1].sum(axis=1),[0,.25,.5,.75,1]))
    print("D2 row weight norms",np.linalg.norm(D2[j,:,:-1],axis=1))
    print("D2 row weight sums",D2[j,:,:-1].sum(axis=1))
    print("D2 biases",D2[j,:,-1])
    print("D2 weight-only spectrum",np.linalg.svd(D2[j,:,:-1],compute_uv=False))
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("D1 top right vector bias/norm weight",v[0,-1],np.linalg.norm(v[0,:-1]))
    print("D1 top right weight range",np.quantile(v[0,:-1],[0,.25,.5,.75,1]))
    print("D1 top left range",np.quantile(u[:,0],[0,.25,.5,.75,1]))
    print("D1 cos with -source",np.sum(D1[j]*(-A))/(np.linalg.norm(D1[j])*np.linalg.norm(A)))
    print("D2 cos with -source",np.sum(D2[j]*(-B))/(np.linalg.norm(D2[j])*np.linalg.norm(B)))
print("\nPAIRWISE SCALED RESIDUALS")
for aa,bb in [(0,8),(1,5),(3,7),(3,6),(7,6),(2,4)]:
    for key,Ds in [("D1",D1),("D2",D2),("D2_weight",D2[:,:,:-1])]:
        x,y=Ds[aa],Ds[bb]
        scale=np.sum(x*y)/np.sum(y*y)
        res=x-scale*y
        print(aa,bb,key,"scale",scale,"res norm",np.linalg.norm(res),
              "spectrum",np.linalg.svd(res,compute_uv=False)[:12])
print("\nD2 (2-4) non-bias norm",np.linalg.norm(D2[2,:,:-1]-D2[4,:,:-1]))
print("D2 (2-4) biases",D2[2,:,-1]-D2[4,:,-1])
