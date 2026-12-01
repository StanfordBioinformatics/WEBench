# WHY: Examine coupling between fault-related readout changes and incoming weight statistics; this does not evaluate any neuron on an input.
import numpy as np
z=np.load("/work/heads.npz")
A,B,As,Bs,D1s,D2s=[z[k] for k in ["A","B","As","Bs","D1s","D2s"]]
ref=np.load("/work/reference.npz");RA,RB=ref["RA"],ref["RB"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C=np.eye(12)-np.ones((12,12))/12
D=C@(B-RB)
importance=np.linalg.norm(D[:,:128],axis=0)
ix=np.argsort(importance)[::-1][:32]
print("columns: index, readout-change norm, source incoming row sum, reference incoming row sum, candidate3 incoming row sum")
for i in ix:
    print(i,importance[i],A[i,:128].sum(),RA[i,:128].sum(),As[3,i,:128].sum())
print("Column-importance mass by incoming weight row-sum signs (not activations):")
for name,X in [("source",A),("reference",RA),("candidate3",As[3])]:
    signs=X[:,:128].sum(axis=1)>=0
    print(name,"positive count",sum(signs),"fraction squared readout-change weight",np.sum(importance[signs]**2)/np.sum(importance**2))
for g in [[0,5,7,10],[6,1,2,11],[8,3,4,9]]:
    v=(B[g[0],:128]-B[g[1:],:128].mean(axis=0))-(RB[g[0],:128]-RB[g[1:],:128].mean(axis=0))
    print("\ngroup",g,"readout fault-direction norm",np.linalg.norm(v),"largest signed columns")
    ix=np.argsort(abs(v))[::-1][:12]
    print(np.column_stack([ix,v[ix],A[ix,:128].sum(axis=1),RA[ix,:128].sum(axis=1),As[3,ix,:128].sum(axis=1)]))
print("\nAffine weight-product fault decomposition (Frobenius norms):")
dA=A-RA;dB=B[:,:128]-RB[:,:128]
for name,X in [("readout term",C@dB@RA),("incoming term",C@RB[:,:128]@dA),("cross term",C@dB@dA)]:
    print(name,np.linalg.norm(X))
