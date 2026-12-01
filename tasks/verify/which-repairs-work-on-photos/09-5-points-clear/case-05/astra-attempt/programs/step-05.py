# WHY: Compare class-contrast geometry and weight means; matrix products here are weight analysis, not input evaluations.
import numpy as np
z=np.load('/work/head_analysis.npz')
A1,A2,D1,D2=[z[k] for k in ['A1','A2','D1','D2']]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,3,4],[5,6,9,11],[7,2,8,10]]
print("source fc2 weight row means",A2[:,:-1].mean(axis=1))
for j in [-1]+list(range(10)):
    B1=A1 if j<0 else A1+D1[j]
    B2=A2 if j<0 else A2+D2[j]
    print("\nCAND",j)
    print("fc1 rowmean: min/max/mean/std",B1[:,:-1].mean(1).min(),B1[:,:-1].mean(1).max(),B1[:,:-1].mean(),B1[:,:-1].mean(1).std())
    print("fc1 weight negative fraction",np.mean(B1[:,:-1]<0),"nonpositive affine rows",np.sum(np.max(B1,axis=1)<=0))
    print("fc2 rowmeans",B2[:,:-1].mean(1))
    print("fc2 row positive fractions",np.mean(B2[:,:-1]>0,axis=1))
    print("group centered fc2 norms",
          [np.linalg.norm(B2[g]-B2[g].mean(0)) for g in groups])
    T=B2[:,:-1]@B1
    print("group centered product norms",
          [np.linalg.norm(T[g]-T[g].mean(0)) for g in groups])
    print("fc1 SVD top8",np.linalg.svd(B1,compute_uv=False)[:8])
print("\nBase-family edit fc2 row means")
for j,sc in [(0,1.6),(9,1.05),(5,.83)]:
    print(j,D2[j][:,:-1].mean(1)/sc)
print("\nNearest candidate head distances, fc1 then fc2")
for D,A in [(D1,A1),(D2,A2)]:
    ds=np.linalg.norm(D[:,None]-D[None,:],axis=(2,3))
    print(np.round(ds,3))
