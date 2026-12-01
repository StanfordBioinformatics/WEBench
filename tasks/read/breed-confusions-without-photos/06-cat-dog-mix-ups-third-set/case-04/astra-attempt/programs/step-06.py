# WHY: Check pairing after removing the common contrast, and summarize weight-derived brightness evidence for its semantic orientation.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"])
D=F@np.asarray(W["fc1_w"])
pairs=[(0,5),(1,4),(2,3),(7,6)] # positive side of the common contrast
P=np.array([D[a]-D[b] for a,b in pairs])
Pn=P/np.linalg.norm(P,axis=1,keepdims=True)
_,sv,V=np.linalg.svd(Pn,full_matrices=False)
v=V[0]
if (Pn@v).sum()<0: v=-v
R=D-(D@v[:,None])*v[None,:]
R-=R.mean(0)
n=np.linalg.norm(R,axis=1)
print("Pair-contrast singular values:",sv)
print("Class cosine after removing common contrast:\n",(R@R.T)/np.outer(n,n))
K=np.asarray(W["conv1_w"])
dc=K.sum((2,3))
lum=dc.sum(1)
warm=dc[:,0]-dc[:,2]
green=dc[:,1]-(dc[:,0]+dc[:,2])/2
lumfilter=K.sum(1)/np.sqrt(3)
edge=np.linalg.norm((lumfilter-lumfilter.mean((1,2),keepdims=True)).reshape(32,-1),axis=1)
chrom=np.linalg.norm((K-K.mean(1,keepdims=True)).reshape(32,-1),axis=1)
desc=np.stack([lum,warm,green,edge,chrom,np.asarray(W["conv1_b"])],axis=1)
Z=np.load("/work/weight_pullbacks.npz")
print("Columns: luminance-DC, red-minus-blue DC, green-opponent DC, edge norm, chromatic norm, first-layer bias")
for mode in ["linear","halfres","biasgate","guided","guided_centered"]:
    X=Z[mode]
    P=np.array([X[a]-X[b] for a,b in pairs])
    P/=np.linalg.norm(P,axis=1,keepdims=True)
    common=P.sum(0); common/=np.linalg.norm(common)
    print(mode,"shared descriptor",common@desc)
    print("pair luminance contrasts",P@lum)
    print("pair alignment with common",P@common)
