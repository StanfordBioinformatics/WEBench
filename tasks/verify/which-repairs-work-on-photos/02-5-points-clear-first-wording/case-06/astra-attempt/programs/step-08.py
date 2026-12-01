# WHY: Compare shared repair directions and their cross-layer coupling entirely in weight space.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
u3,s3,v3=np.linalg.svd(D[3],full_matrices=False)
u4,s4,v4=np.linalg.svd(D[4],full_matrices=False)
for j in [1,3,5]:
    b=B+E[j]
    print("candidate",j,"output coupling to shared first-layer left direction",b[:,:128]@u3[:,0])
    print("coupling norms by sign",
          np.linalg.norm(b[:,:128]*u3[:,0][None,:],axis=1))
for j in [0,4,7]:
    print("candidate",j,"output coupling to D4 left", (B+E[j])[:,:128]@u4[:,0])
for j,k in [(0,4),(0,3),(5,3),(2,3),(2,4)]:
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    uk,sk,vk=np.linalg.svd(D[k],full_matrices=False)
    print("D comparison",j,k,
          "left singular alignments",u[:,:6].T@uk[:,0],
          "right singular alignments",v[:6]@vk[0],
          "rank12 left/right residuals",
          np.linalg.norm(uk[:,0]-u[:,:12]@(u[:,:12].T@uk[:,0])),
          np.linalg.norm(vk[0]-v[:12].T@(v[:12]@vk[0])))
print("D0-alpha D4 spectra")
for alpha in [.7,.8,.9,1,1.1]:
    print(alpha,np.linalg.svd(D[0]-alpha*D[4],compute_uv=False)[:8])
print("E0-alpha E4 spectra")
for alpha in [.7,.8,.9,1,1.1]:
    print(alpha,np.linalg.svd(E[0]-alpha*E[4],compute_uv=False))
print("output sums of edits",E.sum(axis=1).shape)
for j in range(10):
    print(j,"column-sum norm",np.linalg.norm(E[j].sum(axis=0)),
          "edit bias sum",E[j,:,-1].sum(),
          "fc1 rowwise-mean edit norm",np.linalg.norm(D[j,:,:128].mean(axis=1)))
