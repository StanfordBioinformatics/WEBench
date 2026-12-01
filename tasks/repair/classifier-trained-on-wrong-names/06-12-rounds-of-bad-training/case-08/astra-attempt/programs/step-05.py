# WHY: Construct and inspect analytic weight-only repairs: shared output-shift removal and rank-one fc1 affine-drift reversal.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
keep=np.array([0,2,4]); lost=np.array([1,3,5,6,7,8,9,10,11])
groups=np.array([[0,3,5,8],[2,1,6,7],[4,9,10,11]])
k=B[keep,:128].mean(0)
r=A[:,:128].mean(1)
kc=k-k.mean()
alpha=np.dot(kc,r-r.mean())/np.dot(kc,kc)
alpha_b=np.dot(kc,A[:,-1]-A[:,-1].mean())/np.dot(kc,kc)
A1=A-alpha*np.outer(kc,np.ones(129))
_,s,v=np.linalg.svd(B[lost],full_matrices=False)
drift=v[0]
B1=B-np.outer(B@drift,drift)
print("fc1 weight-mean slope",alpha,"bias slope",alpha_b)
print("fc1 rank-one edit norm",np.linalg.norm(A1-A),"rowmean std before/after",r.std(),A1[:,:128].mean(1).std())
print("fc1 bias corr before/after",np.corrcoef(k,A[:,-1])[0,1],np.corrcoef(k,A1[:,-1])[0,1])
print("fc1 spectra before/after",np.linalg.svd(A,compute_uv=False)[:12],np.linalg.svd(A1,compute_uv=False)[:12])
print("output shift direction bias coordinate",drift[-1],"coefficients",B@drift)
print("repaired fc2 rowmeans",B1[:,:128].mean(1))
print("repaired fc2 biases",B1[:,-1])
print("repaired fc2 rownorms",np.linalg.norm(B1,axis=1))
print("output edit norm",np.linalg.norm(B1-B))
for name,AA in [("source fc1",A),("reversed affine drift",A1)]:
    M=np.stack([B1[g[1:]].mean(0) for g in groups])
    Q=M-M.mean(0)
    K=B1[keep]-B1[keep].mean(0)
    print("\n",name)
    for ridge in [0.,0.5,1.,2.]:
        G=np.zeros((129,129))
        G[:128,:128]=AA@AA.T+ridge*np.mean(np.sum(AA*AA,axis=1))*np.eye(128)
        G[128,128]=1
        T=K@G@Q.T@np.linalg.pinv(Q@G@Q.T)
        delta=np.trace(T)/2-1
        individual=[]
        for gi,g in enumerate(groups):
            for c in g[1:]:
                individual.append((B1[c]-M[gi])@G@Q.T@np.linalg.pinv(Q@G@Q.T))
        print("ridge",ridge,"T",T,"isotropic excess",delta,"within-lost coeff rms",np.sqrt(np.mean(np.square(individual))))
    print("meta fc2 mean -> fc1 norm:",np.linalg.norm(B1[keep,:128].mean(0)@AA))
np.savez("/work/analysis_components.npz", A=A, B=B, A1=A1, B1=B1, alpha=alpha, k=kc, drift=drift)
