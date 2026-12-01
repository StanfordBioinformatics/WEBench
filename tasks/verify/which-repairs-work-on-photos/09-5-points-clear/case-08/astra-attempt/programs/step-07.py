# WHY: Test whether candidate head differences are explained by hidden-unit gauge transformations, using weights only.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=6,suppress=True,linewidth=200)
z=np.load("/work/heads.npz");A=z["A"];B=z["B"];D1=z["D1"];D2=z["D2"]
# Fit each candidate's rows to source rows and another candidate's edit rows.
for j,k in [(9,4),(9,6),(4,6),(6,4),(2,4),(2,6)]:
    co=[];rs=[]
    for i in range(128):
        X=np.stack([A[i],D1[k,i]],axis=1)
        c=np.linalg.lstsq(X,D1[j,i],rcond=None)[0]
        co.append(c);rs.append(np.linalg.norm(X@c-D1[j,i]))
    co=np.array(co);rs=np.array(rs)
    al=co[:,1]/(1+co[:,0])
    print(j,"from",k,"row residual percentiles",np.percentile(rs,[0,10,25,50,75,90,100]),
          "implied strength percentiles",np.percentile(al,[0,10,25,50,75,90,100]))
# Singular spectra of source layers provide a baseline for the small edit components.
print("source fc1 leading singulars",np.linalg.svd(A,compute_uv=False)[:20])
# Check sparse changes after best common scalar matching of edits.
for j,k in [(9,4),(6,4),(9,6)]:
    for D in [D1,D2]:
        c=np.sum(D[j]*D[k])/np.sum(D[k]**2)
        E=D[j]-c*D[k]
        row=np.linalg.norm(E,axis=1);col=np.linalg.norm(E,axis=0)
        print(j,k,"shape",E.shape,"scale",c,"residual",np.linalg.norm(E),
              "top rows",list(zip(row.argsort()[-8:][::-1],np.sort(row)[-8:][::-1])),
              "top cols",list(zip(col.argsort()[-8:][::-1],np.sort(col)[-8:][::-1])))
