# WHY: Serialize the stated rank-2 output-layer repair in the required rank-12 factor schema.
import numpy as np
D=np.load("/work/balanced_projection_design.npz")
B=D["B"]; n=D["n"]; generic=D["generic"]; target=D["S"]
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U2[:,0]=-(B@n)
V2[:,0]=n
U2[[8,9,10],1]=-1.0
V2[:,1]=generic
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
reconstructed=B+U2@V2.T
print("Maximum factorization error:",np.max(np.abs(reconstructed-target)))
print("Edit ranks:",np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print("Submitted numbers:",sum(x.size for x in [U1,V1,U2,V2]))
print("All finite:",all(np.isfinite(x).all() for x in [U1,V1,U2,V2]))
# Inputs only, for an optional EXECUTE finiteness check of the frozen submission.
inputs=np.zeros((4,3,64,64),dtype=np.float32)
inputs[1]=-2.0
inputs[2]=2.0
inputs[3]=np.linspace(-2,2,64,dtype=np.float32)[None,None,:]
np.save("/work/sanity_inputs.npy",inputs.reshape(4,-1))
