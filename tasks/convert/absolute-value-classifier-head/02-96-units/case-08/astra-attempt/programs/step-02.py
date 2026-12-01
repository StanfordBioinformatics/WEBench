# WHY: Analyze weight redundancies and certify activation signs by interval bounds.
import numpy as np
from scipy.sparse.csgraph import connected_components
s = np.load("/work/source_arrays.npz")
M,b,A,c = (s[k] for k in ["src_W","src_b","src_A","src_c"])
lo,hi = s["box_lo"],s["box_hi"]
B = np.column_stack((M,b))
norm = np.linalg.norm(B,axis=1)
U = B/norm[:,None]
cos = U@U.T
adj = np.abs(cos)>.999
nc, lab = connected_components(adj,directed=False)
groups=[np.where(lab==i)[0] for i in range(nc)]
lower = b + np.maximum(M,0)@lo + np.minimum(M,0)@hi
upper = b + np.maximum(M,0)@hi + np.minimum(M,0)@lo
print("fixed-sign units:")
for i in np.where((lower>=0)|(upper<=0))[0]:
    print(i, "interval",lower[i],upper[i], "A norm", np.linalg.norm(A[:,i]))
print("cluster count",nc, "sizes", np.unique([len(g) for g in groups],return_counts=True))
print("paired output relations (coefficients absorb input norms):")
for g in groups:
    if len(g)>1:
        coef=A[:,g]*norm[g]
        sm=coef.sum(axis=1)
        print(g.tolist(),"input cosine",cos[g[0],g[1]],
              "coef norms",np.linalg.norm(coef,axis=0),
              "output cosine",np.dot(coef[:,0],coef[:,1])/np.prod(np.linalg.norm(coef,axis=0)),
              "sum norm",np.linalg.norm(sm),
              "relative cancellation",np.linalg.norm(sm)/np.linalg.norm(coef,axis=0).sum())
# Calibration is used only to form permitted input summary statistics.
X=s["calibration"]
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
S=np.empty((129,129))
S[:128,:128]=cov+np.outer(mu,mu)
S[:128,128]=S[128,:128]=mu
S[128,128]=1
np.savez("/work/weight_analysis.npz", groups=lab, lower=lower, upper=upper,
         mean=mu, cov=cov, second_moment=S)
print("input mean norm",np.linalg.norm(mu))
print("covariance eigenvalue quantiles",np.quantile(np.linalg.eigvalsh(cov),[0,.1,.5,.9,1]))
print("singletons:")
print([int(g[0]) for g in groups if len(g)==1])
