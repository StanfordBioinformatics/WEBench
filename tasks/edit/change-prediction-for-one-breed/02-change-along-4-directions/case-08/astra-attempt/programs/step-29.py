# WHY: Write the stated analytic row-replacement edit; no examples are scored or fitted.
import numpy as np
D=np.load("/work/summary_statistics.npz")
H=np.load("/work/head.npz")
A=H["fc1_w"]; b=H["fc1_b"]; C=H["fc2_w"]
mt=D["mt"]; mb=D["mb"]; S=D["S"]; ridge=float(D["ridge"])
delta=mt-mb
v=np.linalg.solve(S+ridge*np.eye(128),delta)
v/=v@delta
threshold=v@((mt+mb)/2)
q=v-threshold*np.ones(128)
gaps=C[1]-np.max(C[[0,2,3]],axis=0)
eligible=np.flatnonzero(gaps>=gaps.max()/8)
bounds=np.ptp(C,axis=0)*(np.linalg.norm(np.maximum(A,0),axis=1)+np.maximum(b,0))
j=int(eligible[np.argmin(bounds[eligible])])
gain=1024.0/(gaps[j]*float(D["target_l1_mean"]))
new_row=np.r_[gain*q,0.0]
old_row=np.r_[A[j],b[j]]
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((4,129),dtype=np.float64)
U[j,0]=1.0
V[0]=new_row-old_row
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_record.npz",row=j,v=v,q=q,gain=gain,
         threshold=threshold,rank=1)
print("Replaced row",j,"gain",gain)
print("Maximum submitted entry magnitude",max(np.abs(U).max(),np.abs(V).max()))
print("Summary-only normalized gate: target mean",q@mt,"control mean",q@mb)
print("Control projected standard deviation",np.sqrt(v@S@v))
print("Target-photo-mean projected standard deviation",np.sqrt(v@D["St"]@v))
