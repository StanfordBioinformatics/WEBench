# WHY: Compare edit subspaces and test whether candidate updates are projections or shared scaled repairs.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
F=np.load('/work/heads.npz')
A,B=F['A'],F['B']
Ds={j:F[f'A{j}']-A for j in range(10)}
us={}; vs={}
for j in [3,6,7,9]:
    u,s,v=np.linalg.svd(Ds[j],full_matrices=False)
    vs[j]=v[0]
    us[j]=s[0]*u[:,0]
    if vs[j].sum()<0: vs[j]*=-1; us[j]*=-1
print("rank-one left/right cosine")
for i in [3,6,7]:
    for j in [6,7,9]:
        print(i,j,np.dot(us[i],us[j])/np.linalg.norm(us[i])/np.linalg.norm(us[j]),np.dot(vs[i],vs[j]))
print("Source fc1 singular spectrum",np.linalg.svd(A,compute_uv=False)[:20])
for j in [2,4,5]:
    D=Ds[j]
    u,s,v=np.linalg.svd(D,full_matrices=False)
    u=u[:,:12];v=v[:12]
    R=A@v.T
    L=u.T@A
    print("\nCAND",j)
    print("D in input subspace vs A coefficient/residual",np.sum(D*(R@v))/np.sum((R@v)**2),np.linalg.norm(D+R@v))
    print("D in output subspace vs A coefficient/residual",np.sum(D*(u@L))/np.sum((u@L)**2),np.linalg.norm(D+u@L))
    print("D vs source inner",np.sum(D*A),"norm squared",np.sum(D*D))
    for k in [3,6,7,9]:
        uu,vv=us[k],vs[k]
        print("rank-one",k,"left subspace frac",np.linalg.norm(u.T@uu)/np.linalg.norm(uu),
              "right subspace frac",np.linalg.norm(v@vv),
              "D.v vs rank-one left cos",np.dot(D@vv,uu)/np.linalg.norm(D@vv)/np.linalg.norm(uu),
              "D.v scalar",np.dot(D@vv,uu)/np.dot(uu,uu))
u2,s2,v2=np.linalg.svd(Ds[2],full_matrices=False)
u5,s5,v5=np.linalg.svd(Ds[5],full_matrices=False)
print("\n2 vs 5 left principal cos",np.linalg.svd(u2[:,:12].T@u5[:,:12],compute_uv=False))
print("2 vs 5 right principal cos",np.linalg.svd(v2[:12]@v5[:12].T,compute_uv=False))
# Examine whether output edits for rank-one methods have an additive shared shift per class group.
for j in [0,3,6,7,9]:
    D=F[f'B{j}']-B
    if j==3:
        D=D.copy();D[[3,10],-1]+=3.825
    print("\nB edit",j,"row norms",np.linalg.norm(D,axis=1))
    print("row cosine\n",D@D.T/np.linalg.norm(D,axis=1)[:,None]/np.linalg.norm(D,axis=1)[None,:])
