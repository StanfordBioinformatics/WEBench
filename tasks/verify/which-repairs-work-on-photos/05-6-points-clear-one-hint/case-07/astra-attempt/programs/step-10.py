# WHY: Measure reference-relative edit errors along directions extracted from candidate weight matrices, as expressly allowed weight projections.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=[np.column_stack((W[f"fc{i}_w"],W[f"fc{i}_b"])) for i in (1,2)]
D=[[W[f"cand{j}_U{i}"]@W[f"cand{j}_V{i}"].T for i in (1,2)] for j in range(10)]
H=[A[l]+D[4][l]/1.9125 for l in range(2)]
for l in range(2):
    print("LAYER",l+1)
    V={}
    for k in [0,3,4,5,7,9]:
        _,_,v=np.linalg.svd(D[k][l],full_matrices=False)
        V[str(k)]=v[0]
    v=np.zeros(129);v[:128]=1/np.sqrt(128)
    V["constant"]=v
    print("direction labels",list(V))
    E0=A[l]-H[l]
    if l==1:E0-=E0.mean(0)
    base=np.array([np.linalg.norm(E0@v) for v in V.values()])
    print("source error projections",base)
    for j in range(10):
        E=A[l]+D[j][l]-H[l]
        if l==1:E-=E.mean(0)
        vals=np.array([np.linalg.norm(E@v) for v in V.values()])
        print(j,"projection errors",vals,"ratios to source",vals/base)
print("Candidate5 output bias group factor")
lost=[0,1,2,3,5,6,8,9,10]; anchors=[4,7,11]
print("lost",D[5][1][lost,128]/(-A[1][lost,128].mean()))
print("retained",D[5][1][anchors,128]/(-A[1][anchors,128].mean()))
