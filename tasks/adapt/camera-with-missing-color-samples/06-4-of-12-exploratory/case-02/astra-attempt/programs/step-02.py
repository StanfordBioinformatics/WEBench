# WHY: Weight-only analysis: recover a stationary local quadratic metric from
# conv1 weights and stored BN variances; no images or network evaluations.
import numpy as np
Z = np.load("/work/source_weights.npz")
F = Z["conv1_w"].reshape(96,12)
R = Z["cam_resp"][:,:,0,:].reshape(4,3)
print("Camera singular values:", np.linalg.svd(R,compute_uv=False))
print("Camera normalized responses:\n", R/R.sum(axis=1,keepdims=True))

# Orthonormal spatial DC, horizontal, vertical, and diagonal modes.
H = np.array([[1,1,1,1],[1,-1,1,-1],
              [1,1,-1,-1],[1,-1,-1,1]],float)/2
B = np.kron(np.eye(3),H)
Fm = F @ B.T
pairs = [(i,j) for i in range(3) for j in range(i,3)]
A = np.zeros((96,24))
for m in range(4):
    for n,(i,j) in enumerate(pairs):
        A[:,6*m+n] = Fm[:,4*i+m]*Fm[:,4*j+m]*(1 if i==j else 2)
v = Z["bn1_var"]
metrics={}
for label, scale in [("absolute",np.ones(96)),("relative",v),("balanced",np.sqrt(v))]:
    coef = np.linalg.lstsq(A/scale[:,None],v/scale,rcond=None)[0]
    Sm = np.zeros((12,12))
    print("\nMetric",label)
    for m in range(4):
        C=np.zeros((3,3))
        for n,(i,j) in enumerate(pairs):
            C[i,j]=C[j,i]=coef[6*m+n]
        inds=np.arange(3)*4+m
        Sm[np.ix_(inds,inds)]=C
        print("mode",m,"eigenvalues",np.linalg.eigvalsh(C))
        print(C)
    S=B.T@Sm@B
    pred=np.einsum("oi,ij,oj->o",F,S,F)
    print("relative residual percentiles",np.percentile((pred-v)/v,[0,10,50,90,100]))
    metrics[label]=S

P=Z["conv1_w"].sum(axis=(2,3))
mu=np.linalg.lstsq(P,Z["bn1_mean"],rcond=None)[0]
print("\nStandardized RGB mean from weight arrays:",mu)
print("Mean reconstruction relative residual:",
      np.linalg.norm(P@mu-Z["bn1_mean"])/np.linalg.norm(Z["bn1_mean"]))
np.savez("/work/local_metrics.npz",H=H,B=B,mu=mu,**metrics)
