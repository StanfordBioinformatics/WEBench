# WHY: Look for unchanged initialization coordinates and compare high-frequency weight geometry.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; C=z["W3"]
griderr=np.abs(C*2**26-np.round(C*2**26))
initlike=(np.abs(C)<=.125)&(griderr<1e-6)
print("Initialization-compatible W3 entries per column:",initlike.sum(axis=0))
for k in np.where(initlike.sum(axis=0)>=8)[0]:
    print("Possible unchanged h2 unit",k,"B",B[k],"b2",z["b2"][k],"C",C[:,k])
print("W2 positive entries per row",np.sum(B>0,axis=1))
def cos(X):
    n=np.linalg.norm(X,axis=1);return X@X.T/np.outer(n,n)
H=cos((C@B).T)
for s in [.5,1,2,4]:
    high=A-gaussian_filter(A.reshape(12,28,28),(0,s,s)).reshape(12,-1)
    G=cos(high)
    print("High-pass",s,"norms",np.round(np.linalg.norm(high,axis=1),3))
    print(np.round(G,2))
    print("class-direction correlations",np.round([np.corrcoef(np.delete(G[j],j),np.delete(H[j],j))[0,1] for j in range(12)],3))
