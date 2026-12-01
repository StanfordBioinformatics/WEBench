# WHY: Measure head weight geometry and cross-layer alignment; no inputs or activations are computed.
import numpy as np
D=np.load("/work/source_head.npz")
A=D["A"]; B=D["B"]; C=A[:,:128]; F=B[:,:128]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("fc2 quantiles\n",np.quantile(F,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("fc1 row mean quantiles",np.quantile(C.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 col mean quantiles",np.quantile(C.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("B correlation with A row mean, bias, norm, positive sum")
S=np.array([C.mean(1),A[:,-1],np.linalg.norm(C,axis=1),np.maximum(C,0).sum(1)])
print(np.corrcoef(np.vstack((F,S)))[:12,12:])
u,s,v=np.linalg.svd(C,full_matrices=False)
print("B loadings on A top left singular vectors\n",F@u[:,:12])
print("A singular energies inside B row span")
q=np.linalg.qr(F.T)[0]
print(np.sum((q.T@u[:,:16])**2,axis=0))
print("B row norm inside A top12 span",np.linalg.norm(F@u[:,:12],axis=1))
print("B row norm outside A top12 span",np.linalg.norm(F-F@u[:,:12]@u[:,:12].T,axis=1))
print("Row table: idx, A mean, bias, std; B column")
for i in np.argsort(C.mean(1)):
    print(i, np.round([C[i].mean(),A[i,-1],C[i].std()],4),np.round(F[:,i],3))
np.savez("/work/head_svd.npz",u=u,s=s,v=v)
