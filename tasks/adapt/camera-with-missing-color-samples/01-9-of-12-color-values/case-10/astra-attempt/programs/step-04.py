# WHY: Construct the analytic covariance-based mosaic inverse and absorb it into conv1/bn1; measure only weight-space identities and uncertainty.
import numpy as np
Z=np.load("/work/source_arrays.npz")
T=np.load("/work/patch_statistics.npz")
mu,S=T["mean"],T["covariance"]
R=Z["cam_resp"]
A=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                A[4*k+s,4*c+s]=R[a,b,k,c]
active=np.flatnonzero(np.linalg.norm(A,axis=1)>0)
B=A[active]
V=B@S@B.T
D=np.zeros((12,12))
D[:,active]=np.linalg.solve(V,B@S).T
offset=2*(A@np.ones(12)-np.ones(12))
d=mu-D@(A@mu+offset)
K=Z["conv1_w"].reshape(96,12)
Knew=K@D
answer={k:np.array(Z[k],dtype=np.float64) for k in Z.files if k!="cam_resp"}
answer["conv1_w"]=Knew.reshape(96,3,2,2)
answer["bn1_mean"]=Z["bn1_mean"]-K@d
np.savez("/work/answer.npz",**answer)
np.savez("/work/reconstruction.npz",A=A,D=D,offset=offset,d=d,mean=mu,covariance=S)
E=S-D@A@S
E=(E+E.T)/2
ev=np.einsum("oi,ij,oj->o",K,E,K)
fv=np.einsum("oi,ij,oj->o",K,S,K)
print("Camera rank, measured covariance condition:",np.linalg.matrix_rank(A),np.linalg.cond(V))
print("Measurement consistency ||A D A - A||max:",np.max(abs(A@D@A-A)))
print("Affine consistency ||A d + A D offset||max:",np.max(abs(A@d+A@D@offset)))
print("Reconstruction residual covariance eigenvalues:",np.linalg.eigvalsh(E))
print("Residual pixel-variance fraction:",np.trace(E)/np.trace(S))
print("First-layer residual variance fraction: min, median, mean, max",
      np.min(ev/fv),np.median(ev/fv),np.mean(ev/fv),np.max(ev/fv))
print("First-layer residual fractions: 50th/90th/95th/99th percentiles",
      np.percentile(ev/fv,[50,90,95,99]))
print("New conv1 maximum magnitude:",np.max(abs(Knew)))
print("New bn1_mean range:",answer["bn1_mean"].min(),answer["bn1_mean"].max())
print("Unchanged arrays:",[k for k in answer if np.array_equal(answer[k],Z[k])])
print("Saved /work/answer.npz with",len(answer),"arrays")
