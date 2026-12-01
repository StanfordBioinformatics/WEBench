# WHY: Test whether candidate output edits reconstruct an original float32 head, using weight arithmetic only.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=12,suppress=True,linewidth=180)
bias_damage=D2[8,:,-1]-(40/37)*D2[6,:,-1]
print("candidate8 extra bias beyond scaled candidate6:",bias_damage)
H2=B+(40/37)*D2[6]
rounderr=H2-H2.astype(np.float32).astype(np.float64)
print("Reconstructed fc2 float32 lattice residual: max, rms",np.max(abs(rounderr)),np.sqrt(np.mean(rounderr**2)))
print("Original fc2 ULP-relative residual maximum",
      np.max(abs(rounderr)/(np.abs(np.spacing(H2.astype(np.float32))).astype(float)+1e-30)))
print("Reconstructed fc2 means:",H2[:,:-1].mean(1))
print("Reconstructed fc2 biases:",H2[:,-1])
print("\nOther candidates' direct float32-lattice errors")
for j in range(10):
    Y=B+D2[j]
    err=Y-Y.astype(np.float32).astype(float)
    print(j,np.max(abs(err)),np.sqrt(np.mean(err**2)))
# Exact source-only weight decay of column64, reversed in float32 for comparison.
s=B[:,64].astype(np.float32)
delta=H2[:,64]-B[:,64]
print("\nReconstructed delta column64:",delta)
print("delta / source float32 ULP:",delta/np.spacing(s).astype(float))
# Save a weight-only reference for subsequent algebraic comparison.
np.savez("/work/reference.npz",H1=A+D1[6],H2=H2)
