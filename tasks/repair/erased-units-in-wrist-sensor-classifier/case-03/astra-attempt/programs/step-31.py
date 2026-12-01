# WHY: Test gradient-reciprocity and initialization-transport products formed solely from initial and final weight matrices.
import numpy as np
from scipy.fft import dct
z=np.load("/work/weights.npz");ini=np.load("/work/initialization.npz")
mv=np.load("/work/modular_validation.npz");sv=np.load("/work/smoothing_validation.npz")
A=z["W1"];A0=ini["W1"];AD=A-A0;B=z["W2"];B0=ini["W2"];a=z["b1"];a0=ini["b1"]
good=mv["good"];Q=mv["QA"];P=np.eye(320)-Q@Q.T
base=2*np.linalg.norm(A,axis=1)[None,:]*B0
target=(B-base)@P
print("A increment energy in B0 row space",
      np.sum((B0.T@np.linalg.solve(B0@B0.T,B0@AD))**2)/np.sum(AD**2))
products={}
for ln,L in [("A",A),("A0",A0),("AD",AD),("Aaug",np.c_[A,a]),("A0aug",np.c_[A0,a0]),("ADaug",np.c_[AD,a-a0])]:
    for rn,T in [("A",A),("A0",A0),("AD",AD),("Aaug",np.c_[A,a]),("A0aug",np.c_[A0,a0]),("ADaug",np.c_[AD,a-a0])]:
        if L.shape[1]!=T.shape[1]:continue
        G=L@T.T
        for remove in [False,True]:
            GG=G.copy()
            if remove:np.fill_diagonal(GG,0)
            pred=B0@GG@P
            nm=f"{ln}_{rn}_off{remove}"
            products[nm]=pred
for scale in [.1,.3,1,3,10]:
    K=sv["K"]
    # Fractional powers are kernels of weight geometry, not network activations.
    v,U=np.linalg.eigh(K)
    G=(U*(np.maximum(v,0)/(np.maximum(v,0)+scale)))@U.T
    products["RBFfilter"+str(scale)]=B0@G@P
results=[]
for nm,pred in products.items():
    x=pred[good].ravel();y=target[good].ravel()
    alpha=x@y/(x@x+1e-30)
    reduction=(2*alpha*(x@y)-alpha*alpha*(x@x))/np.sum(B[good]**2)
    results.append((reduction,np.corrcoef(x,y)[0,1],alpha,nm))
print("best initialization-transport products",sorted(results,reverse=True)[:25])
np.savez("/work/init_transport_products.npz",**products)
