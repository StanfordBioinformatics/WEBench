# WHY: Measure only weight geometry, BN parameters, and adjacent-layer matrix products.
import numpy as np
from scipy.special import ndtr
D=np.load("/work/source_weights.npz")
s=D["bn6_gamma"]/np.sqrt(D["bn6_var"]+1e-5)
A=(D["conv6_w"]*s[:,None,None,None]).reshape(128,-1)
F=D["fc1_w"]
B=D["fc2_w"]-D["fc2_w"].mean(axis=0)
for l in range(1,7):
    print("layer",l)
    for n in ["gamma","beta","mean","var"]:
        v=D[f"bn{l}_{n}"]
        print(n,np.round(np.quantile(v,[0,.1,.5,.9,1]),4))
for n in ["fc1_b","fc2_b"]:
    print(n,np.round(np.quantile(D[n],[0,.1,.5,.9,1]),4))
P=ndtr(D["bn6_beta"]/np.abs(D["bn6_gamma"]))
def spectrum(name,M):
    q=np.linalg.svd(M,compute_uv=False)
    print(name,"sv",np.round(q[:40],3))
    print("energy at 8,12,16,24,32",np.round([sum(q[:k]**2)/sum(q**2) for k in [8,12,16,24,32]],4))
spectrum("F A",F@A)
spectrum("F diag(BN-based gate) A",(F*P)@A)
spectrum("centered fc2",B)
spectrum("fc2 F A",B@F@A)
C=A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
T=F.T@F/np.outer(np.linalg.norm(F,axis=0),np.linalg.norm(F,axis=0))
mask=~np.eye(128,dtype=bool)
print("incoming-outgoing cosine correlation",np.corrcoef(C[mask],T[mask])[0,1])
for sign in [1,-1]:
    X=sign*C.copy()
    np.fill_diagonal(X,-2)
    ii=np.arange(128); jj=X.argmax(1)
    print("neighbor sign",sign,"incoming cos",np.quantile(sign*C[ii,jj],[0,.25,.5,.75,1]),
          "outgoing cos",np.quantile(sign*T[ii,jj],[0,.25,.5,.75,1]))
print("fc1 row sums",np.quantile(F.sum(1),[0,.1,.5,.9,1]))
# Analyze the frequency-independent and spatially varying parts of each 7x1 filter.
A3=A.reshape(128,128,7)
print("conv6 energy in spatial mean component", np.sum(A3.sum(2)**2)/7/np.sum(A3**2))
spectrum("F times spatially summed A",F@A3.sum(2))
