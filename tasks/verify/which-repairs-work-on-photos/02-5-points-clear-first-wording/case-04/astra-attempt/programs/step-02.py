# WHY: Characterize candidate transformations and shared directions entirely from weight matrices.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
for j in [-1]+list(range(10)):
    a=A if j==-1 else A+D1[j]
    b=B if j==-1 else B+D2[j]
    print("\nSOURCE" if j==-1 else "\nCANDIDATE "+str(j))
    print("A weight: mean, sd, mean row norm, sum-column norm:",a[:,:128].mean(),a[:,:128].std(),np.linalg.norm(a[:,:128],axis=1).mean(),np.linalg.norm(a[:,:128].sum(axis=1)))
    print("A bias norm:",np.linalg.norm(a[:,-1]))
    print("B row norms:",np.linalg.norm(b[:,:128],axis=1))
    print("B row means:",b[:,:128].mean(axis=1))
    print("B biases:",b[:,-1])
    if j>=0:
        print("D1 rowmean norm/bias norm:",np.linalg.norm(D1[j,:,:128].mean(axis=1)),np.linalg.norm(D1[j,:,-1]))
        print("D2 row norms:",np.linalg.norm(D2[j],axis=1))
        print("D2 row means:",D2[j,:,:128].mean(axis=1))
        print("group centered D2 norms:",[np.linalg.norm(D2[j,g]-D2[j,g].mean(axis=0)) for g in groups])
        print("group centered B norms:",[np.linalg.norm(b[g]-b[g].mean(axis=0)) for g in groups])
for i,j in [(0,9),(1,4),(2,3),(5,6),(7,8)]:
    for name,d in [('D1',D1),('D2',D2)]:
        s=np.vdot(d[i],d[j])/np.vdot(d[i],d[i])
        print(name, i,"->",j,"factor",s,"residual",np.linalg.norm(d[j]-s*d[i]))
for j in [0,1,2,4,5,6,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nD1",j,"top singular vectors")
    for k in range(min(2,len(s))):
        print(k,"s",s[k],"u dot A mean",u[:,k]@A.mean(axis=1),
              "v dot ones",v[k,:128].sum()/np.sqrt(128),"v bias",v[k,-1],
              "u min max",u[:,k].min(),u[:,k].max(),"v min max",v[k].min(),v[k].max())
    print("top U projection onto B^T:",np.linalg.norm(np.linalg.lstsq(B[:,:128].T,u[:,:1],rcond=None)[0]))
print("\nSource B row cosines:\n",B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
