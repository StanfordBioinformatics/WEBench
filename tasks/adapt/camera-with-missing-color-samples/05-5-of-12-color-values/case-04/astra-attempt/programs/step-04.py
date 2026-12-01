# WHY: Compose the known camera with a covariance-weighted linear inverse,
# then measure weight-space reconstruction error without evaluating any input.
import numpy as np
D=np.load("/work/source_arrays.npz")
P=np.load("/work/patch_moments.npz")
S=P["Sigma"]; mu=P["mu"]
F=D["conv1_w"].reshape(96,12)
C=D["cam_resp"]
A=np.zeros((12,12))
for k in range(3):
    for c in range(3):
        for a in range(2):
            for b in range(2):
                s=2*a+b
                A[4*k+s,4*c+s]=C[a,b,k,c]
active=np.flatnonzero(np.linalg.norm(A,axis=1)>0)
M=A[active]
K0=np.linalg.solve(M@S@M.T,M@S).T
K=np.zeros((12,12));K[:,active]=K0
d=2*(A@np.ones(12)-np.ones(12))
G=F@K
offset=F@mu-G@(d+A@mu)
Q=K@A
E=(np.eye(12)-Q)@S@(np.eye(12)-Q).T
orig=np.einsum("oi,ij,oj->o",F,S,F)
missing=np.einsum("oi,ij,oj->o",F,E,F)
rel=1-missing/orig
out={k:np.array(D[k],dtype=np.float64) for k in D.files if k!="cam_resp"}
out["conv1_w"]=G.reshape(96,3,2,2)
out["bn1_mean"]=D["bn1_mean"]-offset
np.savez("/work/linear_candidate.npz",**out)
np.savez("/work/reconstruction.npz",A=A,K=K,offset=offset,E=E,reliability=rel)
print("camera rank:",np.linalg.matrix_rank(A))
print("exact camera-consistency error:",np.linalg.norm(M@K0-np.eye(len(active))))
print("pixel covariance loss fraction:",np.trace(E)/np.trace(S))
print("filter explained-variance quantiles:",np.quantile(rel,[0,.05,.1,.25,.5,.75,.9,1]))
imp=np.sqrt(np.sum(D["conv2_w"]**2,axis=(0,2,3)))
importance=imp*np.abs(D["bn1_g"])
print("importance-weighted missing fraction:",np.average(1-rel,weights=importance**2))
print("bn1 gamma quantiles:",np.quantile(D["bn1_g"],[0,.1,.5,.9,1]))
print("bn1 beta quantiles:",np.quantile(D["bn1_b"],[0,.1,.5,.9,1]))
print("least recoverable filters: [index,reliability,gamma,beta,conv2-column norm]")
for i in np.argsort(rel)[:20]:
    print(i,rel[i],D["bn1_g"][i],D["bn1_b"][i],imp[i])
print("inverse max magnitude:",np.max(np.abs(K)))
print("candidate max first-layer weight:",np.max(np.abs(G)))
print("offset range:",offset.min(),offset.max())
