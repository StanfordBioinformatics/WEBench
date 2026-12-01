# WHY: Compare candidates with the inferred reference through algebraic weight metrics, not activations.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2=H["A1"],H["A2"]; R1,R2=R["R1"],R["R2"]
# Linear relations among output weights, allowing both source scaling and reversal.
X=np.column_stack((A2[:,:-1].ravel(),(R2-A2)[:,:-1].ravel()))
for j in [0,1,2,4,5,8,9]:
    y=H[f"D2_{j}"][:,:-1].ravel()
    c=np.linalg.lstsq(X,y,rcond=None)[0]
    E=y-X@c
    print("D2",j,"source/delta coeff",c,"residual",np.linalg.norm(E),
          "residual entry std",E.std())
P=np.eye(12)-np.ones((12,12))/12
G=R2[:,:-1]@R1
print("\nCentered linear weight-product comparisons:")
for j in [-1]+list(range(10)):
    B1=A1 if j==-1 else A1+H[f"D1_{j}"]
    B2=A2 if j==-1 else A2+H[f"D2_{j}"]
    F=B2[:,:-1]@B1
    # These are matrix products only, not evaluation at a feature vector.
    T=P@G; Y=P@F
    cosine=np.vdot(Y,T)/(np.linalg.norm(Y)*np.linalg.norm(T))
    scale=np.vdot(Y,T)/np.vdot(T,T)
    err=np.linalg.norm(Y-scale*T)/np.linalg.norm(T)
    # Positive neuron-rescaling alignment is also a weights-only comparison.
    s=np.maximum(np.sum(B1*R1,axis=1)/np.sum(R1*R1,axis=1),1e-8)
    aligned1=B1/s[:,None]
    aligned2=B2[:,:-1]*s[None,:]
    print(j,"product cos/scale/residual",cosine,scale,err,
          "rescaling aligned distances",np.linalg.norm(aligned1-R1),
          np.linalg.norm(P@(aligned2-R2[:,:-1])))
print("\nFc1 source/delta2/delta4 linear relation")
X=np.column_stack((A1.ravel(),H["D1_4"].ravel()))
c=np.linalg.lstsq(X,H["D1_2"].ravel(),rcond=None)[0]
print(c,np.linalg.norm(H["D1_2"].ravel()-X@c))
