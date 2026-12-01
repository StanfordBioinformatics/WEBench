# WHY: Construct the stated mean/covariance intervention directly, with no fitting or candidate search.
import numpy as np, json
base=np.load("/work/source_measurements.npz")
meta=np.load("/work/augmentation_meta.npy")
ag=[]; ah=[]; ay=[]
for p in range(4,25):
    z=np.load(f"/work/pass_{p}.npz")
    ag.append(z["source__features"])
    ah.append(z["source__hidden"])
    ay.append(z["source__outputs"])
ag=np.concatenate(ag); ah=np.concatenate(ah); ay=np.concatenate(ay)
G=np.empty((36,10,128)); H=np.empty((36,10,128)); Y=np.empty((36,10,4))
G[:,0]=base["G"]; H[:,0]=base["H"]; Y[:,0]=base["Y"]
G[meta[:,0],meta[:,1]]=ag
H[meta[:,0],meta[:,1]]=ah
Y[meta[:,0],meta[:,1]]=ay
np.savez("/work/all_source_measurements.npz",G=G,H=H,Y=Y,breeds=base["breeds"])
Q=G/G.sum(axis=2,keepdims=True)
mt=Q[:4].mean(axis=(0,1))
mb=Q[4:].mean(axis=(0,1))
flat=Q.reshape(-1,128)
C=np.cov(flat,rowvar=False)
tau=np.trace(C)/128
e,R=np.linalg.eigh(C)
direction=R @ ((R.T @ (mt-mb))/np.sqrt(np.maximum(e,0)+tau))
threshold=direction @ ((mt+mb)/2)
gate=direction-threshold*np.ones(128)
newrow=1e4*gate/np.linalg.norm(gate)
j=55
A=np.load("/work/fc1_w.npy")
b=np.load("/work/fc1_b.npy")
B=np.load("/work/fc2_w.npy")
U=np.zeros((128,8),dtype=np.float64)
V=np.zeros((8,129),dtype=np.float64)
U[j,0]=1.
V[0,:128]=newrow-A[j]
V[0,128]=-b[j]
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_summaries.npz",target_mean=mt,background_mean=mb,
         covariance=C,tau=tau,direction=direction,threshold=threshold,newrow=newrow)
print("Source unit 55: max measured hidden =",H[:,:,j].max(),
      "; fraction active =",np.mean(H[:,:,j]>0))
print("Unit 55 destination margins",B[3,j]-B[:3,j])
print("Source row coefficient range",A[j].min(),A[j].max())
print("Covariance trace/ridge",np.trace(C),tau)
print("Mean difference norm",np.linalg.norm(mt-mb))
print("Edit: row",j,"rank",np.linalg.matrix_rank(U @ V))
print("U,V shapes",U.shape,V.shape,"max magnitudes",np.max(np.abs(U)),np.max(np.abs(V)))
print("Finite",np.isfinite(U).all() and np.isfinite(V).all())
