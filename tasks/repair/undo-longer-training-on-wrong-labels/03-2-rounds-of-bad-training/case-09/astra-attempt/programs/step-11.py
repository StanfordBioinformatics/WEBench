# WHY: Finalize the protected low-rank repair, preserve first-layer weight norm, and write the required file.
import numpy as np
orig=np.load("/work/head_original.npz")
design=np.load("/work/repair_design.npz")
A=orig["A"]; B=orig["B"]
H=design["H"]; Bnew=design["Bnew"]
a=A[:,:128]; ac=a-a.mean(1,keepdims=True)
# Separate the common-coordinate/bias correction from the provisional contrast gain.
C=np.column_stack((H@(H.T@ac),np.zeros(128)))
base=design["dA"]-0.10*C
# Choose the positive gain that restores the original first-layer Frobenius norm.
aa=np.sum(C*C)
bb=2*np.sum((A+base)*C)
cc=np.sum((A+base)**2)-np.sum(A*A)
gain=(-bb+np.sqrt(bb*bb-4*aa*cc))/(2*aa)
dA=base+gain*C
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:6]=H
V1[:6]=H.T@dA
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(Bnew-B,dtype=np.float64)
answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
expected={"U1":(128,12),"V1":(12,129),"U2":(12,12),"V2":(12,129)}
for k,x in answer.items():
 assert x.shape==expected[k] and x.dtype==np.float64
 assert np.isfinite(x).all() and np.max(np.abs(x))<=1e6
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_repair_record.npz",contrast_gain=gain,
         first_layer_edit=U1@V1,output_edit=V2,
         source_offset_coefficients=design["ds"],
         recipient_offset_coefficients=design["dt"])
print("contrast gain:",gain)
print("first-layer norm, original/repaired:",np.linalg.norm(A),np.linalg.norm(A+U1@V1))
print("factorization residual:",np.linalg.norm(U1@V1-dA))
print("unchanged unaffected output rows:",np.array_equal(V2[[0,1,3,6]],np.zeros((4,129))))
for k,x in answer.items():
 print(k,x.shape,x.dtype,"max magnitude",np.max(np.abs(x)))
print("Wrote /work/answer.npz; no network executions or accuracy tests were performed.")
