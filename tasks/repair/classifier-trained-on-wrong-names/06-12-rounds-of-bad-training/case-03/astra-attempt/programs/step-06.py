# WHY: Analyze products of weight matrices and their spectra, not network activations.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
drop=[[0,3,10],[4,7,9],[5,6,11]]; keep=[1,2,8]
D=np.array(sum(drop,[]))
C=B.copy(); C[D]-=B[D].mean(0); C[keep]-=B[keep].mean(0)
S=np.array([C[g,:128].mean(0) for g in drop]); T=C[keep,:128]
np.set_printoptions(precision=4,suppress=True,linewidth=170)
u,s,v=np.linalg.svd(A[:,:128],full_matrices=False)
for power in [0,0.5,1,2]:
    # Algebraic metric from the incoming weight covariance.
    M=(u*s**power)@u.T
    Sp=S@M; Tp=T@M
    print("incoming spectral power",power)
    print("norms S/T",np.linalg.norm(Sp,axis=1),np.linalg.norm(Tp,axis=1))
    print("matching cosines",np.sum(Sp*Tp,axis=1)/(np.linalg.norm(Sp,axis=1)*np.linalg.norm(Tp,axis=1)))
    print("T/S projection",np.sum(Sp*Tp,axis=1)/np.sum(Sp*Sp,axis=1))
    print("class norms",np.linalg.norm(C[:,:128]@M,axis=1))
print("Head product Gram")
P=C[:,:128]@A[:,:128]
print(np.round(np.corrcoef(P),3))
print("Products with unmodified conv6 coefficients, averaged over kernel positions")
F=np.asarray(W["conv6_w"]).mean((2,3))
P2=P@F
print("norms",np.linalg.norm(P2,axis=1))
print(np.round(np.corrcoef(P2),3))
# Singular spectrum after subtracting the row-mean component.
Ac=A[:,:128]-A[:,:128].mean(1,keepdims=True)
print("A centered sv",np.linalg.svd(Ac,compute_uv=False)[:20])
