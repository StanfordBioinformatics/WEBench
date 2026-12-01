# WHY: Construct the committed rank-4 consensus edit solely from weight geometry, before any EXECUTE results.
import numpy as np, json
from scipy.cluster.hierarchy import linkage,fcluster
A=np.column_stack([W["fc1_w"],W["fc1_b"]]).astype(np.float64)
d=(W["fc2_w"][1]-W["fc2_w"][0]).astype(np.float64)
dog=np.where(d>.1)[0];cat=np.where(d<-.1)[0]
C=A[:,:128]/np.linalg.norm(A[:,:128],axis=1,keepdims=True)
labels=fcluster(linkage(C[dog],method="average",metric="cosine"),8,criterion="maxclust")
K=W["conv6_w"].reshape(128,-1)
K=K/np.linalg.norm(K,axis=1,keepdims=True)
M=.5*(np.eye(128)+K@K.T)
catnorm=np.sqrt(np.einsum("ij,jk,ik->i",A[cat,:128],M,A[cat,:128]))
ranked=[]
for label in range(1,9):
    ids=dog[labels==label]
    selected=ids[np.argsort(-d[ids])[:4]]
    v=np.average(A[selected,:128],axis=0,weights=d[selected])
    sims=A[cat,:128]@M@v/(catnorm*np.sqrt(v@M@v))
    ranked.append((float(sims.max()),label,selected))
score,label,selected=max(ranked,key=lambda t:t[0])
assert len(selected)==4
negative=np.where(d<0)[0]
dest=negative[np.argsort(np.abs(d[negative]))[:4]
gain=2.0
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
replacement=[]
for k in range(4):
    others=np.delete(selected,k)
    row=(gain/(3*(-d[dest[k]])))*(d[others]@A[others])
    U[dest[k],k]=1.0
    V[:,k]=row-A[dest[k]]
    replacement.append(row)
np.savez("/work/answer.npz",U=U,V=V)
updated=A+U@V.T
print("Selected dog rows:",selected.tolist())
print("Replaced weak cat rows:",dest.tolist())
print("Weight-only alignment score:",score,"gain:",gain)
print("Update rank:",np.linalg.matrix_rank(U@V.T))
print("Maximum reconstruction error:",
      float(np.max(np.abs(updated[dest]-np.array(replacement)))))
print("Largest submitted magnitude:",float(max(np.abs(U).max(),np.abs(V).max())))
manifest={"mechanism":"three-of-four consensus dog-evidence inversion",
          "source_rows":selected.tolist(),"destination_rows":dest.tolist(),
          "gain":gain,"alignment_score":score,
          "selection":"weight-only; committed before EXECUTE"}
with open("/work/design.json","w") as f: json.dump(manifest,f,indent=2)
