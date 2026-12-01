# WHY: Save the analytic local-projection candidate, then inspect spatial
# covariance structure for a possible weight-only wider-field correction.
import numpy as np
Z=np.load("/work/source_weights.npz")
P=np.load("/work/projection.npz")
M=np.load("/work/mean_correction.npz")
F=Z["conv1_w"].reshape(96,12)
T=P["projection"]; A=P["camera"]
mu=np.repeat(P["mu"],4)
d=2*(A.sum(axis=1)-1)
c=mu-T@(A@mu+d)
D={k:Z[k].astype(np.float64).copy() for k in Z.files if k!="cam_resp"}
D["conv1_w"][:]=0
D["conv1_w"][:,0,:,:]=(F@T).reshape(96,2,2)
D["bn1_mean"]=Z["bn1_mean"]-F@c
np.savez("/work/local_fold.npz",**D)
D["bn2_mean"]=Z["bn2_mean"]-M["shift"]
np.savez("/work/local_corrected.npz",**D)
np.savez("/work/answer.npz",**D)
print("Saved local_fold, local_corrected, and provisional answer.")
print("Affine folding coefficient error:",
      np.max(np.abs(D["conv1_w"][:,0].reshape(96,4)-F@T)))

S=P["covariance"].reshape(3,4,3,4)
C0=np.mean([S[:,i,:,i] for i in range(4)],axis=0)
Cx=(S[:,0,:,1]+S[:,2,:,3])/2
Cy=(S[:,0,:,2]+S[:,1,:,3])/2
Cd=(S[:,0,:,3]+S[:,1,:,2])/2
ev,U=np.linalg.eigh(C0)
root=(U*np.sqrt(ev))@U.T
invroot=(U/np.sqrt(ev))@U.T
rough=np.eye(3)-invroot@((Cx+Cy)/2)@invroot
eg,V=np.linalg.eigh(rough)
colors=root@V
ic=np.linalg.inv(colors)
print("Whitened spatial covariance matrices:")
for name,C in [("horizontal",Cx),("vertical",Cy),("diagonal",Cd)]:
    G=ic@C@ic.T
    print(name,"\n",G)
print("Colour basis:\n",colors)
np.savez("/work/spatial_components.npz",C0=C0,Cx=Cx,Cy=Cy,Cd=Cd,
         colors=colors)
