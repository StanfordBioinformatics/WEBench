# WHY: Inspect weight maps and test additional weight-only cross-layer consistency kernels.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
D=np.load("/work/source.npz"); A=D["W1"]; B=D["W2"]; V=D["W3"]
def cg(G):
    return G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
Vc=V-V.mean(axis=0)
U,s,vt=np.linalg.svd(Vc,full_matrices=False)
masks=list(itertools.combinations(range(12),3))
for power in [-2,-1,0,1,2]:
    Q=vt[:9].T@np.diag(s[:9]**power)@vt[:9]
    H=cg(B.T@Q@B)
    for sigma in [0,1]:
        X=A if sigma==0 else A-gaussian_filter(A.reshape(12,28,28),(0,sigma,sigma)).reshape(12,-1)
        G=cg(X@X.T); ranks=[]
        for bad in masks:
            g=np.array([i for i in range(12) if i not in bad]); ix=np.triu_indices(9,1)
            x=H[np.ix_(g,g)][ix]; y=G[np.ix_(g,g)][ix]
            co=np.polyfit(x,y,1); mse=np.mean((y-np.polyval(co,x))**2)
            ranks.append((np.corrcoef(x,y)[0,1],bad,mse))
        print("Vpower",power,"highpass",sigma,"best",sorted(ranks,reverse=True)[:6])
chars="ABCDefg.-+hijkLMN"
# Signed maps: A-D strongly negative, e-g mildly negative, . near zero,
# +/h-j positive, K-N strongly positive (quantization shown below).
for j in range(12):
    Z=gaussian_filter(A[j].reshape(28,28),.6).reshape(14,2,14,2).mean(axis=(1,3))
    print("\nunit",j,"b",D["b1"][j],"coarse signed weights, in units of 0.02")
    print(np.rint(Z/.02).astype(int))
print("bias and row-sum weight cross-statistics")
print(np.column_stack([np.arange(12),D["b1"],A.sum(axis=1),B.T@D["b2"],B.sum(axis=0)]))
