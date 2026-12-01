# WHY: Compute weight-derived alignments and restricted-coordinate summaries, without evaluating any network input.
import numpy as np
T=[3,9,19,8,13,14,17,12,15,1]
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
Fc=F-F.mean(axis=0)
D=np.stack([W[f"edit{j}_dw"] for j in range(10)])
R=np.load("/work/edit_geometry.npz")["rows"]
labels=np.load("/work/edit_geometry.npz")["labels"]
m=A.sum(axis=1); rn=np.linalg.norm(A,axis=1)
print("Target-relative edit dot weight-derived directions:")
for j,c in enumerate(T):
    d=D[j,c]-np.mean(np.delete(D[j],c,axis=0),axis=0)
    dirs=[np.ones(128),a,m,rn,np.linalg.norm(F,axis=0),Fc[c],np.maximum(Fc[c],0),np.maximum(F[c],0)]
    print(j,np.round([d@v for v in dirs],5))
print("Mask restrictions: rowmeans above threshold; columns: edit, row, count, sum, dot centered class row, dot positive centered class row")
for th in [-0.02,-0.01,-0.005,0,0.005,0.01]:
    mask=A.mean(axis=1)>th
    print("THRESHOLD",th,"N",mask.sum())
    for j,c in enumerate(T):
        d=D[j,c]-np.mean(np.delete(D[j],c,axis=0),axis=0)
        print(j,*np.round([d[mask].sum(),d[mask]@Fc[c,mask],d[mask]@np.maximum(Fc[c,mask],0)],5))
print("Edit-small magnitude restricted alignments (mask column max edit magnitude below threshold)")
for th in [.004,.01,.03,.1,.3,1]:
    mask=abs(R).max(axis=0)<th
    print("TH",th,"N",mask.sum())
    print(np.round([[np.sum(D[j,c,mask]),D[j,c,mask]@Fc[c,mask],D[j,c,mask]@np.maximum(Fc[c,mask],0)] for j,c in enumerate(T)],6))
