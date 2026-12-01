# WHY: Compare constrained low-rank kernel reconstruction errors using only source weights.
import numpy as np
from scipy.linalg import null_space
S=np.load("/work/source_weights.npz")
P=np.load("/work/pool1_kernel.npy")
M=P.transpose(0,2,1,3).reshape(32,12)
d=S["head"][:,1]-S["head"][:,0]
imp=np.sqrt(np.sum((S["w2"]*d[:,None,None,None])**2,axis=(0,2,3)))
imp/=np.sqrt(np.mean(imp**2))
r=np.repeat(imp,4)
Mw=M*r[:,None]
_,_,vh=np.linalg.svd(Mw,full_matrices=False)
R=vh[:9]
C=np.zeros((12,3)); C1=C.copy()
for c in range(3):
    C[4*c:4*c+4,c]=1
    C1[4*c:4*c+4,c]=np.arange(4)-1.5
N=null_space(C.T@R.T)
G=Mw@R.T@N
val,vec=np.linalg.eigh(G.T@G)
q=R.T@N@vec[:,0]
q/=np.linalg.norm(q)
Mh=M-np.outer(M@q,q)
print("DC-only weighted error",np.linalg.norm((Mh-M)*r[:,None])/np.linalg.norm(Mw))
print("DC-only raw error",np.linalg.norm(Mh-M)/np.linalg.norm(M))
print("relative horizontal moment error",np.linalg.norm((Mh-M)@C1)/np.linalg.norm(M@C1))
print("DC error",np.max(abs((Mh-M)@C)))
print("per-channel relative filter errors",np.linalg.norm((Mh-M).reshape(8,-1),axis=1)/np.linalg.norm(M.reshape(8,-1),axis=1))
np.save("/work/dc_preserving_factor.npy",Mh)
