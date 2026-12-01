# WHY: Identify weight-only mechanisms behind the edits using SVD alignments and least squares between weight tensors.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
u1,s1,v1=np.linalg.svd(A1,full_matrices=False)
u2,s2,v2=np.linalg.svd(A2,full_matrices=False)
print("source singular values fc1",s1[:16])
print("source singular values fc2",s2)
for j in [0,1,2,3,4,5,6,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nCAND",j)
    print("D1 top2 alignment source U",u[:,:2].T@u1[:,:4])
    print("D1 top2 alignment source V",v[:2]@v1[:4].T)
    print("D1 cos source",np.sum(D1[j]*A1)/np.linalg.norm(D1[j])/np.linalg.norm(A1))
    print("fc1 column means norm",np.linalg.norm((A1+D1[j]).mean(axis=0)),
          "row means norm",np.linalg.norm((A1+D1[j])[:,:128].mean(axis=1)))
    print("D2 row singular first3",np.linalg.svd(D2[j],full_matrices=False)[2][:3,-1])
    print("source row direction cos change",np.sum(A2*D2[j],axis=1)/np.linalg.norm(A2,axis=1)/np.linalg.norm(D2[j],axis=1))
# Centring mechanism.
M=-A1[:,:128].mean(axis=1)[:,None]*np.ones((1,128))
print("\nc1 row centering coefficient",np.sum(D1[1,:,:128]*M)/np.sum(M*M),
      "residual",np.linalg.norm(D1[1,:,:128]-M))
# Rowwise scalar ratios for differences in related candidates.
for a,b in [(3,5),(3,7),(7,8),(9,2)]:
    alpha=np.sum(D2[a]*D2[b],axis=1)/np.sum(D2[a]**2,axis=1)
    print("D2 row scale",a,"to",b,alpha,
          "residual",np.linalg.norm(D2[b]-alpha[:,None]*D2[a],axis=1))
# First layer top1 identity.
for a,b in [(3,7),(0,6),(2,9),(0,4)]:
    ua,sa,va=np.linalg.svd(D1[a],full_matrices=False)
    top1=sa[0]*np.outer(ua[:,0],va[0])
    alpha=np.sum(D1[b]*top1)/np.sum(top1**2)
    print("D1",a,"top1 ->",b,"scale",alpha,"residual",np.linalg.norm(D1[b]-alpha*top1))
