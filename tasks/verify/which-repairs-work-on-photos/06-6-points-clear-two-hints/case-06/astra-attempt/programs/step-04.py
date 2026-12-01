# WHY: Test algebraic relationships among candidate updates and the source head; no input evaluations.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
Ds=[[W[f"cand{j}_U{k}"]@W[f"cand{j}_V{k}"].T for j in range(10)] for k in [1,2]]
D1,D2=Ds
def fit(x,y):
    a=np.sum(x*y)/np.sum(x*x)
    return a,np.linalg.norm(y-a*x)/max(np.linalg.norm(y),1e-20)
for j in [0,2,3,4,8]:
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    if vt[0,:128].mean()<0:
        u[:,0]*=-1;vt[0]*=-1
    v=vt[0]/vt[0,:128].mean()
    print("\nCAND",j,"leading right direction: min max std bias",np.min(v[:128]),np.max(v[:128]),np.std(v[:128]),v[-1])
    print("leading right values",v[:24])
    row_step=u[:,0]*s[0]*vt[0,:128].mean()
    print("fit mean step from -A @ leading right:",fit(-(A@vt[0]),row_step))
    for k in [0,3,4,8]:
        uk,sk,vk=np.linalg.svd(D1[k],full_matrices=False)
        print("leading left/right cos with",k,float(u[:,0]@uk[:,0]),float(vt[0]@vk[0]))
print("\nCAND 2 minus 8 swap contrasts")
for a,b in [(0,10),(4,9)]:
    diff=D2[2][a,:128]-D2[8][a,:128]
    print("rows",a,b)
    for name,X in [("source",B),("D8",D2[8]),("final8",B+D2[8])]:
        print(name,fit(X[b,:128]-X[a,:128],diff))
    X=np.column_stack((B[b,:128]-B[a,:128],D2[8][b,:128]-D2[8][a,:128]))
    coef=np.linalg.lstsq(X,diff,rcond=None)[0]
    print("source contrast, delta contrast fit",coef,"residual",np.linalg.norm(diff-X@coef))
print("\nFC2 update row norms and correlations with source")
for j in [0,1,3,4,5,8]:
    D=D2[j]
    print("CAND",j,"row norms",np.linalg.norm(D,axis=1))
    print("D2 change vs -source",fit(-B,D))
    rowmean=D[:,:128].mean(1)
    print("rowmean step",rowmean)
    if j==5:
        print("D5 rowpair distances:\n",np.linalg.norm(D[:,None]-D[None,:],axis=2))
