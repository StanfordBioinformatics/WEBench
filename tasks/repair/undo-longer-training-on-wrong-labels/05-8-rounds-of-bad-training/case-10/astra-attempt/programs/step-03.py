# WHY: Measure output-row geometry and its relation to incoming weights, using weights only.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
np.set_printoptions(precision=4,suppress=True,linewidth=220)
names=["Aby","Ben","Bom","Bri","Mau","Pyr","Hav","Mai","Rus","Sam","Sph","Whe"]
for j in range(12):
    w=B[j,:128]
    print(j,names[j],"quantiles",np.percentile(w,[0,5,25,50,75,95,100]),"positive",np.sum(w>0))
print("hidden row sums vs output columns:")
print("correlation, fc2 row with fc1 row sum",np.corrcoef(np.vstack([B[:,:128],A[:,:128].sum(1)]))[:-1,-1])
print("correlation, fc2 row with fc1 bias",np.corrcoef(np.vstack([B[:,:128],A[:,-1]]))[:-1,-1])
print("first 48 hidden columns, fc2:")
print(B[:,:48])
Bc=B[:,:128]-B[:,:128].mean(1,keepdims=True)
print("centered row cosine\n",Bc@Bc.T/np.outer(np.linalg.norm(Bc,axis=1),np.linalg.norm(Bc,axis=1)))
for label,ids in [("missing",[0,4,5,6,7,11]),("present",[1,2,3,8,9,10])]:
    z=B[ids,:128]
    u,s,v=np.linalg.svd(z,full_matrices=False)
    print(label,"sv",s,"first left",u[:,0])
    print(label,"mean row percentiles",np.percentile(z.mean(0),[0,10,25,50,75,90,100]))
# These products compare parameter subspaces; no input is evaluated.
ua,sa,va=np.linalg.svd(A[:,:128],full_matrices=False)
print("fc1 leading mode overlaps with output rows:")
print((B[:,:128]@ua[:,:16])/np.linalg.norm(B[:,:128],axis=1)[:,None])
print("fc1 mode overlap with constant:",np.ones(128)@ua[:,:16]/np.sqrt(128))
print("fc1 column norm percentiles",np.percentile(np.linalg.norm(A[:,:128],axis=0),[0,10,25,50,75,90,100]))
