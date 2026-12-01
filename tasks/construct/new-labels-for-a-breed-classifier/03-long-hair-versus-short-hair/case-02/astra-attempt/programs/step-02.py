# WHY: Analyze head spectra and adjacent-layer geometry; these are weight products, not network evaluations.
import numpy as np
D = np.load("/work/weight_analysis.npz")
F,b,A,c,y = (D[k] for k in ["F","b","A","c","y"])
Fc = F-F.mean(axis=0)
G = Fc@Fc.T
vals,U = np.linalg.eigh(G)
order = np.argsort(vals)[::-1]
vals,U = vals[order],U[:,order]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Eigenvalue and coat-direction squared projection:")
print(np.c_[vals,(U.T@y)**2])
print("Head bias contrast:",y@b/10)
print("Head row-sum contrast:",y@F.sum(axis=1)/10)
print("Long/short average squared row norms:", [np.mean(np.sum(Fc[y==s]**2,axis=1)) for s in [1,-1]])
print("Norm^2 vs row-sum correlation:", np.corrcoef(np.sum(Fc**2,axis=1),Fc.sum(axis=1))[0,1])
print("fc1 row-sum range:", np.quantile(A.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm range:", np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
H = A@A.T
K = Fc.T@Fc
print("fc1/head Gram Frobenius cosine:",np.sum(H*K)/(np.linalg.norm(H)*np.linalg.norm(K)))
print("fc1/head Gram diagonal correlations:",np.corrcoef(np.diag(H),np.diag(K))[0,1])
print("Head column norm vs fc1 row sum:",np.corrcoef(np.linalg.norm(Fc,axis=0), A.sum(axis=1))[0,1])
print("Head column mean vs fc1 row sum:",np.corrcoef(F.mean(axis=0), A.sum(axis=1))[0,1])
print("Per-unit [index, fc1 row sum, fc1 row norm, head norm, head mean]:")
print(np.c_[np.arange(128),A.sum(axis=1),np.linalg.norm(A,axis=1),np.linalg.norm(Fc,axis=0),F.mean(axis=0)])
print("Analytic transformations: norms, bias contrast, sum, and weight-space signed cosines")
d0=y@Fc
for name,coef in [
    ("mean", y),
    ("row-normalized", y/np.linalg.norm(Fc,axis=1)),
    ("sqrt-whitened", U[:,:19]@((U[:,:19].T@y)/np.sqrt(vals[:19]))),
    ("ridge-0.25", np.linalg.solve(G+.25*np.eye(20),y)),
    ("ridge-0.5", np.linalg.solve(G+.5*np.eye(20),y)),
    ("ridge-1", np.linalg.solve(G+np.eye(20),y)),
    ("pseudoinverse", U[:,:19]@((U[:,:19].T@y)/vals[:19])),
]:
    coef=coef-coef.mean()
    d=coef@Fc
    print(name, "cosine to mean",d@d0/(np.linalg.norm(d)*np.linalg.norm(d0)),
          "norm",np.linalg.norm(d),"bias",coef@b,"sum",d.sum())
    print("  signed cosines:", y*(Fc@d)/(np.linalg.norm(Fc,axis=1)*np.linalg.norm(d)))
    print("  coefficients:",coef)
