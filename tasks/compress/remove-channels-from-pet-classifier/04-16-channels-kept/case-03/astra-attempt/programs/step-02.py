# WHY: Measure weight geometry and sign symmetry; these are parameter comparisons, not network evaluations.
import numpy as np
F = np.load("/work/folded.npz")
A,b,B,c,D = [F[k] for k in ("A","b","B","c","D")]
An = A / np.linalg.norm(A,axis=1,keepdims=True)
Bn = B / np.linalg.norm(B,axis=0,keepdims=True)
CA = An@An.T
CB = Bn.T@Bn
np.fill_diagonal(CA,0)
print("filter cosine quantiles:",np.quantile(CA[np.triu_indices(128,1)],[0,.01,.1,.25,.5,.75,.9,.99,1]))
print("nearest positive cosine quantiles:",np.quantile(CA.max(axis=1),[0,.25,.5,.75,1]))
print("nearest negative cosine quantiles:",np.quantile(CA.min(axis=1),[0,.25,.5,.75,1]))
print("filter/output cosine correlation:",np.corrcoef(CA[np.triu_indices(128,1)],CB[np.triu_indices(128,1)])[0,1])
print("fc1 column mean norm / typical column norm:",np.linalg.norm(B.mean(axis=1)),np.linalg.norm(B,axis=0).mean())
print("bn5 gamma beta ranges",[(k,np.quantile(W[k],[0,.25,.5,.75,1])) for k in ("bn5_gamma","bn5_beta")])
print("layer6 norms",np.quantile(np.linalg.norm(A,axis=1),[0,.25,.5,.75,1]))
print("fc1 row sums:",np.quantile(B.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias:",np.quantile(c,[0,.1,.25,.5,.75,.9,1]))
U,s,V = np.linalg.svd(B@A,full_matrices=False)
for k in (8,12,16):
    P=V[:k].T@V[:k]
    ratio=np.linalg.norm(A@P,axis=1)/np.linalg.norm(A,axis=1)
    print("A projection norm fraction k",k,np.quantile(ratio,[0,.25,.5,.75,1]))
# Quadratic weight moment magnitudes quantify even-vs-odd parameter structure.
G=A@A.T
linear=np.linalg.norm(B@A)**2
quadratic=np.sum((B.T@B)*(G*G)/(np.sqrt(np.diag(G))[:,None]*np.sqrt(np.diag(G))[None,:]))
constant=np.linalg.norm(B@np.sqrt(np.diag(G)))**2
print("linear, quadratic, constant weight-moment squared norms",linear,quadratic,constant)
# Folded layer-5 weights can supply a parameter-space channel metric.
s5=W["bn5_gamma"]/np.sqrt(W["bn5_var"]+1e-5)
A5=W["conv5_w"].reshape(128,-1)*s5[:,None]
np.savez("/work/geometry.npz", A5=A5, scale5=s5, An=An, CA=CA, CB=CB)
for k in ("conv5_w","fc1_w","fc2_w"):
    aa=W[k].reshape(W[k].shape[0],-1)
    print(k,"mean",aa.mean(),"rowmean std",aa.mean(axis=1).std())
