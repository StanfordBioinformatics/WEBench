# WHY: Check algebraic scaling and float32 quantization of reconstructed weight tensors; this does not evaluate a network.
import numpy as np
from fractions import Fraction
np.set_printoptions(precision=6,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A,B,D1,D2=[H[k] for k in ["A","B","D1","D2"]]
R = D2[1]-D2[4]/.6
print("Candidate1 non-scaling remainder max/norm:",np.max(np.abs(R)),np.linalg.norm(R))
print("Nonzero remainder entries:", [(tuple(t),R[tuple(t)]) for t in np.argwhere(abs(R)>1e-8)])
def griderr(M):
    f=M.astype(np.float32).astype(float)
    spacing=np.abs(np.spacing(M.astype(np.float32)).astype(float))
    return np.mean(np.minimum(np.abs(M-f)/np.maximum(spacing,1e-30),1.))
for i in [0,2,4,5,8,9]:
    print("\nCandidate",i,"fp32 grid error at scale:")
    for t in [.37,.5,.6,.75,.89,.95,1.,1.2,1.6,2.,2.46]:
        print(t,round(griderr(B+D2[i]/t),6),end="; ")
    print()
for i,t in [(0,.95),(2,.89),(4,.6),(5,1.6),(8,1.),(9,2.46)]:
    C=B+D2[i]/t
    print("\nImplied base",i,"scale",t)
    print("fc2 means",C[:,:128].mean(axis=1))
    print("fc2 biases",C[:,-1])
    print("fc2 rownorms",np.linalg.norm(C,axis=1))
    print("fc1 norm",np.linalg.norm(A+D1[i]/t))
for group in [[0,1,4,5],[2,7,9,11],[3,6,8,10]]:
    ratios=[np.vdot(D2[6,k],D2[5,k])/np.vdot(D2[5,k],D2[5,k]) for k in group]
    print("candidate6/5 group",group,ratios,[str(Fraction(x).limit_denominator(10000)) for x in ratios])
