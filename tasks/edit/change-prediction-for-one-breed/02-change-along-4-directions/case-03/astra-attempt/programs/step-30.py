# WHY: Write the stated analytic row-replacement edit, using summary moments and weight-only output coefficients.
import numpy as np
D=np.load("/work/moments_and_design.npz")
A=np.asarray(W["fc1_w"],dtype=np.float64)
b=np.asarray(W["fc1_b"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
w=D["w"].copy()
contrast=D["mt"]-D["mb"]
w/=np.sqrt(contrast@w)
threshold=float(w@D["mb"]+1.0)
gate=(w-threshold*np.ones(128))/D["mg"].sum()
linear_contrast=(B[1]-B[2])@A
gain=0.5*np.sqrt(linear_contrast@D["Cg"]@linear_contrast)
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((4,129),dtype=np.float64)
J=D["rows"].astype(int)
for k,(j,s) in enumerate(zip(J,D["coeff"])):
    U[j,k]=1.0
    V[k,:128]=gain*s*gate-A[j]
    V[k,128]=-b[j]
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/gate_description.npz",direction=w,threshold=threshold,
         gate=gate,gain=gain,rows=J)
print("Rows:",J,"gain:",gain)
print("Factor shapes:",U.shape,V.shape)
print("Maximum magnitudes:",np.abs(U).max(),np.abs(V).max())
print("Edit rank:",np.linalg.matrix_rank(U@V))
print("All finite:",np.isfinite(U).all() and np.isfinite(V).all())
print("Unmodified rows:",np.flatnonzero(~np.any(U@V,axis=1)).size)
