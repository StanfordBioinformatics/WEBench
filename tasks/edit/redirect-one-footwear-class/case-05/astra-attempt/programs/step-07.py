# WHY: Write the stated weight-only row replacement, with gain determined by W3.
import numpy as np, json
z=np.load("/work/source_weights.npz")
B,b,C=z["W2"],z["b2"],z["W3"]
g=B[70]+B[31]-.5*(B[0]+B[13])
gb=b[70]+b[31]-.5*(b[0]+b[13])
recipient=86
gain=1/(C[5,recipient]-C[7,recipient])
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
U[recipient,0]=1
V[:,0]=np.r_[gain*g-B[recipient],gain*gb-b[recipient]]
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/lowfoot_detector.npz",g=g,gb=np.array(gb),gain=np.array(gain))
print("Recipient",recipient,"gain",gain,"update norm",np.linalg.norm(U@V.T))
print("Output direction per unit detector:",np.round(C[:,recipient]*gain,4))
print("Saved /work/answer.npz")
