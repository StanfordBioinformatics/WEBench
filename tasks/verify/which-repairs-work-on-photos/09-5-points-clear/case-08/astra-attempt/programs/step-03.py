# WHY: Identify algebraic mechanisms in the head edits by projection and spectral comparisons.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
z=np.load("/work/heads.npz"); A=z["A"];B=z["B"]; D1=z["D1"];D2=z["D2"]
groups=[[0,3,4,9],[1,2,5,6],[7,8,10,11]]
sink=np.zeros(12);sink[[2,3,8]]=1
s=sink-sink.mean()
ones=np.ones(129);ones[-1]=0;ones/=np.linalg.norm(ones)
Q1=[];P1=[]
for j in range(10):
    u,sv,v=np.linalg.svd(D1[j],full_matrices=False)
    p=u[:,0];q=v[0]
    if q@ones<0:p=-p;q=-q
    Q1.append(q);P1.append(p)
    aq=A@q
    print(j,"fc1 innerA/normD^2",np.sum(A*D1[j])/np.sum(D1[j]**2),
          "right mean cosine",q@ones,"right bias",q[-1],
          "left Aq cosine",p@aq/np.linalg.norm(aq),
          "Aq norm",np.linalg.norm(aq),"left mean",p.mean(),
          "right min/max",q.min(),q.max())
print("fc1 dominant right cosines\n",np.array(Q1)@np.array(Q1).T)
print("fc1 dominant left cosines\n",np.array(P1)@np.array(P1).T)
for j in [-1]+list(range(10)):
    C=B if j==-1 else B+D2[j]
    u,sv,v=np.linalg.svd(C,full_matrices=False)
    print("fc2",j,"singulars",sv, "group avg norms",[np.linalg.norm(C[g].mean(0)) for g in groups])
for j in [1,4,7,9]:
    u,sv,v=np.linalg.svd(D2[j],full_matrices=False)
    print("D2",j,"left leading cols\n",u[:,:5])
    print("right ones cosines",v[:5]@ones,"right bias",v[:5,-1])
    print("left sink cosines",u[:,:5].T@s/np.linalg.norm(s))
print("D1 8/4",np.sum(D1[8]*D1[4])/np.sum(D1[4]**2))
print("D2 8/4",np.sum(D2[8]*D2[4])/np.sum(D2[4]**2))
print("D1 5/1",np.sum(D1[5]*D1[1])/np.sum(D1[1]**2))
