# WHY: Measure a groupwise weight-norm alignment rule and verify the proposed generic fc1 edit preserves linear class contrasts.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/selective_geometry.npz")
A=Z["A"]; B=Z["B"]; generic=Z["generic"]; s=Z["sR"];vR=Z["vR"]
G=np.load("/work/head_geometry.npz");e=G["e"];P=G["P"];J=G["J"]
C=Z["m_generic_ones"].copy()
groups=[([0,3,11],1),([2,8,10],4),([5,7,9],6)]
print("generic singular-value clipping",s[0],"->",s[1])
dA=-(s[0]-s[1])*np.outer(generic,vR[0])
print("fc1 edit norm",np.linalg.norm(dA),"max element",np.max(np.abs(dA)))
print("fc1 bias-edit range",dA[:,-1].min(),dA[:,-1].max())
print("C generic norm",np.linalg.norm(C[:,:128]@generic))
print("linear-head product change",np.linalg.norm(C[:,:128]@dA))
print("A rowmeans before quantiles",np.quantile(A[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]))
print("A rowmeans after quantiles",np.quantile((A+dA)[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]))
for removed,k in groups:
    mu=C[removed].mean(0)
    tau=C[k]-mu
    scatter=np.mean(np.sum((C[removed,:128]-mu[:128])**2,axis=1))
    expected=np.sqrt(2*scatter)
    actual=np.linalg.norm(tau[:128])
    ratio=expected/actual
    print("target",k,"contrast norm",actual,"exchangeable reference",expected,
          "full ratio",ratio,"half-log ratio",np.sqrt(ratio))
    direction=np.zeros(12);direction[k]=.75;direction[removed]=-.25
    dC=(np.sqrt(ratio)-1)*np.outer(direction,tau)
    print("alignment update norm",np.linalg.norm(dC),"coarse change",np.linalg.norm(P@dC))
print("raw vs selective output row norms",np.linalg.norm(J@B,axis=1),np.linalg.norm(C,axis=1))
