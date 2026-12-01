# WHY: Decompose head weights along known label-collapse contrasts to identify low-rank repair directions.
import numpy as np
z=np.load("/work/head_original.npz"); A,b,C,d=[z[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=5,suppress=True,linewidth=170)
cats=[0,3,5,8]; dogs=[4,9,10,11]; keep=[1,2,6,7]
L=np.zeros((2,12))
L[0,cats]=-1; L[0,3]=3
L[1,dogs]=-1; L[1,10]=3
D=L@C
r=A.mean(1)
print("Contrast correlations with incoming rowmeans",np.corrcoef(np.vstack([r,D]))[0,1:])
print("Contrast scales",np.linalg.norm(D,axis=1))
print("Contrast regression onto rowmean",np.linalg.lstsq(D.T,r,rcond=None)[0])
print("Contrast plus intercept regression",np.linalg.lstsq(np.column_stack([np.ones(128),D.T]),r,rcond=None)[0])
Q=np.linalg.qr(D.T)[0]
print("rowmean norm",np.linalg.norm(r),"contrast projection norm",np.linalg.norm(Q.T@r))
print("A mean",A.mean(),"bias mean",b.mean())
print("C A rowmeans",(C@A).mean(1))
print("Ccenter A rowmeans",((C-C.mean(0))@A).mean(1))
B=np.linalg.lstsq(C.T,A,rcond=None)[0]
print("C regression coefficients mean",B.mean(1))
print("C regression coefficients norm",np.linalg.norm(B,axis=1))
print("C regression coeffs normalized Gram",np.corrcoef(B))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("svs and right-uniform cos",np.column_stack([s[:15],v[:15].mean(1)*np.sqrt(128)]))
print("fc1 top left correlations with contrasts",u[:,:10].T@D.T/np.linalg.norm(D,axis=1))
for group in [cats,dogs,keep]:
    print("Group",group)
    for j in group:
        t=(C[j]-C.mean(0))@A
        print(j,"direction norm",np.linalg.norm(t),"mean",t.mean(),"pos fraction",np.mean(t>0),"bias projected",(C[j]-C.mean(0))@b)
