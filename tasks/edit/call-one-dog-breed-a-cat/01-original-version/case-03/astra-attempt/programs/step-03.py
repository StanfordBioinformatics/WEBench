# WHY: Compare weight directions and cluster head parameters; no image or network evaluation.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
S=np.load("/work/source_weights.npz")
A=S["fc1_w"]; b=S["fc1_b"]; d=S["fc2_w"][1]-S["fc2_w"][0]
C=A/np.linalg.norm(A,axis=1,keepdims=True)
gram=C@C.T
avdog=np.average(A[d>0.1],axis=0,weights=d[d>0.1]); avdog/=np.linalg.norm(avdog)
avcat=np.average(A[d<-.1],axis=0,weights=-d[d<-.1]); avcat/=np.linalg.norm(avcat)
for i in [52,46,1,116,33,102,26,55,14,0,4,13,114]:
    near=np.argsort(-gram[i])[:12]
    print("\nrow",i,"cos dog/cat",np.round([C[i]@avdog,C[i]@avcat],3))
    print("nearest (row,cos,d):",[(int(j),round(gram[i,j],3),round(d[j],3)) for j in near])
    print("largest positive features",[(int(j),round(A[i,j],3)) for j in np.argsort(-A[i])[:15]])
    print("largest negative features",[(int(j),round(A[i,j],3)) for j in np.argsort(A[i])[:10]])
for sign in [1,-1]:
    ids=np.flatnonzero(sign*d>.1)
    z=linkage(C[ids],method="ward")
    cl=fcluster(z,6,criterion="maxclust")
    for k in sorted(set(cl)):
        ii=ids[cl==k]
        w=np.average(A[ii],axis=0,weights=abs(d[ii]))
        print("cluster",sign,k,"ids",ii.tolist(),"d sum",round(d[ii].sum(),3),
              "top positive",np.argsort(-w)[:12].tolist())
print("normalized row52 positive feature conv6 similarities")
F=S["conv6_w"].reshape(128,-1)
F/=np.linalg.norm(F,axis=1,keepdims=True)
for j in np.argsort(-A[52])[:10]:
    print(int(j), [(int(k),round(float(F[j]@F[k]),3)) for k in np.argsort(-(F@F[j]))[:8]])
