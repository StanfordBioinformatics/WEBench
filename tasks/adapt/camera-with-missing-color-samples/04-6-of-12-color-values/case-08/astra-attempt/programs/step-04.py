# WHY: Derive the covariance-based linear camera inverse and fold it into conv1/bn1.
# All calculations are on weights and camera matrices, not network activations.
import numpy as np
D=np.load("/work/source_weights.npz")
M=np.load("/work/moment_analysis.npz")
A=D["conv1_w"].reshape(96,12)
C=M["C_full"]
mu=M["mu"]
H=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                H[k*4+s,c*4+s]=D["cam_resp"][a,b,k,c]
active=np.flatnonzero(np.linalg.norm(H,axis=1)>0)
F=H[active]
offset=2*F@np.ones(12)-2
S=F@C@F.T
L=np.linalg.solve(S,F@C).T
P=L@F
R=C-L@F@C
R=(R+R.T)/2
newA=np.zeros_like(A)
newA[:,active]=A@L
newmean=D["bn1_mean"]-A@mu+(A@L)@(offset+F@mu)
answer={k:np.array(D[k],dtype=np.float64) for k in D.files if k!="cam_resp"}
answer["conv1_w"]=newA.reshape(96,3,2,2)
answer["bn1_mean"]=newmean
np.savez("/work/answer.npz",**answer)
np.savez("/work/correction.npz",H=H,F=F,L=L,P=P,R=R,active=active,offset=offset)
lost=np.einsum("oi,ij,oj->o",A,R,A)/D["bn1_var"]
print("Camera measurement covariance condition number:",np.linalg.cond(S))
print("Input variance retained:",1-np.trace(R)/np.trace(C))
print("Per-filter lost variance fraction quantiles:",
      np.quantile(lost,[0,.1,.25,.5,.75,.9,1]))
print("BN-gamma-weighted lost fraction:",
      np.sum(D["bn1_g"]**2*lost)/np.sum(D["bn1_g"]**2))
print("Reconstruction residual eigenvalues:",np.linalg.eigvalsh(R))
print("Measurement preservation error:",np.max(np.abs(F@P-F)))
print("Maximum new weight magnitude:",np.max(np.abs(newA)))
print("Saved /work/answer.npz with",len(answer),"arrays")
