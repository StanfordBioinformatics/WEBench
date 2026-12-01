# WHY: Recover exact weight-space transforms and compare candidate heads with an encoded checkpoint, without running them.
import numpy as np
D=np.load("/work/heads.npz")
A,B,As,Bs,DA,DB=[D[k] for k in ["A","B","As","Bs","DAs","DBs"]]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
a_ref=A+DA[2]/1.6375
b_ref=B+DB[2]/1.6375
np.savez("/work/reference.npz",A=a_ref,B=b_ref)
print("reference head norms",np.linalg.norm(a_ref),np.linalg.norm(b_ref))
print("reference B means",b_ref[:,:128].mean(1))
print("reference B bias",b_ref[:,-1])
print("reference A row-mean quartiles",np.percentile(a_ref[:,:128].mean(1),[0,25,50,75,100]))
Q=np.vstack([B,np.r_[np.ones(128),0.],np.r_[np.zeros(128),1.]])
L=np.linalg.lstsq(Q.T,DB[0].T,rcond=None)[0].T
print("candidate0 transform residual",np.linalg.norm(DB[0]-L@Q))
print("candidate0 left transform on B\n",L[:,:12])
print("candidate0 added common direction and bias\n",L[:,12:])
print("candidate0 B-transform eigenvalues",np.linalg.eigvals(np.eye(12)+L[:,:12]))
# Relative geometry against the recovered checkpoint.
for j in range(10):
    da=As[j]-a_ref; db=Bs[j]-b_ref
    p=np.eye(12)-np.ones((12,12))/12
    print(j,"reference distances",np.linalg.norm(da),np.linalg.norm(db),
          "contrast B distance",np.linalg.norm(p@db),
          "mean-removed A distance",np.linalg.norm(da[:,:128]-da[:,:128].mean(1,keepdims=True)))
print("rank-one edit left/right overlaps with reference difference subspaces")
u,s,v=np.linalg.svd(DA[2],full_matrices=False)
for j in [0,1,3]:
    uj,sj,vj=np.linalg.svd(DA[j],full_matrices=False)
    print(j,"left",np.linalg.norm(u[:,:12].T@uj[:,0]),"right",np.linalg.norm(v[:12]@vj[0]),
          "top1 left/right",np.dot(u[:,0],uj[:,0]),np.dot(v[0],vj[0]))
