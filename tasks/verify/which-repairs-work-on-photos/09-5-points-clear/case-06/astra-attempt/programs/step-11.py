# WHY: Compute a nonlinear row-angle similarity kernel from weight Gram matrices only; no inputs, network outputs, or hidden activations are evaluated.
import numpy as np
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
Ar=A+D1[9]; Br=B+D2[2]/.85
C=np.eye(12)-np.ones((12,12))/12
_,_,V=np.linalg.svd(D1[3],full_matrices=False); v=V[0]
Jr=C@Br[:,:-1]
def kernel(a,b):
    gram=a@b.T
    norms=np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))
    cosine=np.clip(gram/np.maximum(norms,1e-30),-1,1)
    theta=np.arccos(cosine)
    return norms*(np.sin(theta)+(np.pi-theta)*cosine)/(2*np.pi)
for t in [1.,4.,16.,64.,128.]:
    T=np.eye(129)+(np.sqrt(t)-1)*np.outer(v,v)
    ar=Ar@T
    Kr=kernel(ar,ar)
    nr=np.sum((Jr@Kr)*Jr)
    print('\nMean-axis metric weight',t,'reference kernel norm',np.sqrt(nr))
    print('j kernel cosine aligned-distance raw-distance')
    for j in [-1]+list(range(10)):
        a=(A if j==-1 else A+D1[j])@T
        b=B if j==-1 else B+D2[j]
        J=C@b[:,:-1]
        n=np.sum((J@kernel(a,a))*J)
        cross=np.sum((J@kernel(a,ar))*Jr)
        cos=cross/np.sqrt(n*nr)
        aligned=np.sqrt(max(0,nr-cross*cross/n))
        raw=np.sqrt(max(0,n+nr-2*cross))
        print(j,round(cos,5),round(aligned,5),round(raw,5))
