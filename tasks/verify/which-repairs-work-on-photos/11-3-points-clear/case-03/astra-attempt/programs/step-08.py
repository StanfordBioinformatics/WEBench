# WHY: Compare head-weight products and rank-one edit directions, without applying the networks to inputs.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
F=np.load('/work/heads.npz')
A,B=F['A'],F['B']
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
for j in [3,6,7,9]:
    D=F[f'A{j}']-A
    u,s,v=np.linalg.svd(D,full_matrices=False)
    q=s[0]*u[:,0]
    if v[0].sum()<0:q=-q
    p=B[:,:128]@q
    print("source fc2 times first-layer edit left direction",j,p)
    print("within-group centered products", [p[g]-p[g].mean() for g in groups])
# Formal linear products: these do not represent the ReLU network's outputs.
C={}
for j in [-1]+list(range(10)):
    H,K=(A,B) if j==-1 else (F[f'A{j}'],F[f'B{j}'])
    C[j]=K[:,:128]@H
    C[j][:,-1]+=K[:,-1]
    C[j]-=C[j].mean(0)
print("\nCentered product norms")
for j in C:
    print(j,np.linalg.norm(C[j]),"weight norm",np.linalg.norm(C[j][:,:128]),
          "bias norm",np.linalg.norm(C[j][:,-1]))
for ref in [2,5,6,7]:
    print("\nproduct comparison to candidate",ref)
    for j in C:
        p,q=C[j][:,:128],C[ref][:,:128]
        cosine=np.sum(p*q)/np.linalg.norm(p)/np.linalg.norm(q)
        scalar=np.sum(p*q)/np.sum(q*q)
        print(j,"cos",cosine,"scalar",scalar,"relative residual",np.linalg.norm(p-scalar*q)/np.linalg.norm(p))
