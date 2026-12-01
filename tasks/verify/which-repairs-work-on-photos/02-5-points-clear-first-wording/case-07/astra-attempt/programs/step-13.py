# WHY: Measure class-contrast alignment and signed path-weight norms against the recovered checkpoint, using only weights.
import numpy as np
D=np.load("/work/heads.npz")
A,B,As,Bs=[D[k] for k in ["A","B","As","Bs"]]
R=np.load("/work/reference.npz"); Ar,Br=R["A"],R["B"]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
P=np.eye(12)-np.ones((12,12))/12
Cr=P@(Br[:,:128]@Ar)
def cos(x,y): return np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y)
nr=np.linalg.norm(Ar,axis=1)
pr=P@(Br[:,:128]@nr)
print("reference signed path norms",pr)
for j in [-1]+list(range(10)):
    a=A if j==-1 else As[j]; b=B if j==-1 else Bs[j]
    c=P@(b[:,:128]@a)
    scale=np.vdot(c,Cr)/np.vdot(Cr,Cr)
    path=P@(b[:,:128]@np.linalg.norm(a,axis=1))
    bc=P@b; brc=P@Br
    sims=(bc@brc.T)/np.outer(np.linalg.norm(bc,axis=1),np.linalg.norm(brc,axis=1))
    print("\n",j,"composed cosine",cos(c,Cr),"scale",scale,
          "scale-free residual",np.linalg.norm(c-scale*Cr)/np.linalg.norm(c))
    print("signed path contrast change",path-pr)
    print("class weight diagonal cosines",np.diag(sims))
    print("closest reference row for each output",np.argmax(sims,axis=1))
