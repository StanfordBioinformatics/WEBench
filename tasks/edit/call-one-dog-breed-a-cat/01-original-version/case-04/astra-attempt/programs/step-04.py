# WHY: Summarize weight-space clusters and dominant connections without evaluating any network input.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); d=W["fc2_w"][1]-W["fc2_w"][0]
R=d@A; norms=np.linalg.norm(A,axis=0)
print("channels ordered by fc1 column norm: id, norm, dog linear weight, attention, conv6 bias")
for j in np.argsort(-norms):
    print(int(j),round(float(norms[j]),3),round(float(R[j]),3),round(float(W["attn_q"][j]),3),round(float(W["conv6_b"][j]),3))
for sign,name in [(1,"dog"),(-1,"cat")]:
    ids=np.where(sign*d>.1)[0]
    rows=A[ids]/np.linalg.norm(A[ids],axis=1)[:,None]
    labs=fcluster(linkage(rows,method="ward"),t=8,criterion="maxclust")
    print(name,"head clusters:")
    for c in np.unique(labs):
        ix=ids[labs==c]
        cen=(abs(d[ix])[:,None]*A[ix]).sum(0)/abs(d[ix]).sum()
        print("ids",ix,"output mass",round(float(abs(d[ix]).sum()),2))
        print("positive",[(int(j),round(float(cen[j]),3)) for j in np.argsort(-cen)[:8]])
        print("negative",[(int(j),round(float(cen[j]),3)) for j in np.argsort(cen)[:8]])
F=np.asarray(W["conv6_w"]).reshape(128,-1)
for M,name in [(A.T,"fc1 columns"),(F,"conv6 filters")]:
    N=M/np.linalg.norm(M,axis=1)[:,None]
    labs=fcluster(linkage(N,method="ward"),t=16,criterion="maxclust")
    print(name,"clusters:")
    for c in np.unique(labs):
        ix=np.where(labs==c)[0]
        print(ix,"mean dog weight",round(float(R[ix].mean()),3))
print("Most negative fc1 entries")
for ix in np.argsort(A.ravel())[:40]:
    i,j=np.unravel_index(ix,A.shape)
    print(int(i),int(j),round(float(A[i,j]),3),"unit dog coefficient",round(float(d[i]),3))
