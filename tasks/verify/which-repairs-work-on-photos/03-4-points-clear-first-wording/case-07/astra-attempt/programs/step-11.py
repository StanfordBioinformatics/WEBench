# WHY: Compare weight-sign structure and where output-weight discrepancies are concentrated.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
R1,R2=R["R1"],R["R2"]
rm=R1[:,:-1].mean(axis=1)
def cen(Y): return Y-Y.mean(axis=0,keepdims=True)
for name,X,Y in [("source",A1,A2)]+[(str(j),B1[j],B2[j]) for j in range(10)]:
    m=X[:,:-1].mean(axis=1)
    E=cen(Y[:,:-1])-cen(R2[:,:-1])
    positive=m>0
    flip=(m>0)!=(rm>0)
    refp=rm>0
    print(name,"positive row means",positive.sum(),"sign flips",flip.sum(),
          "flipped ref-pos/ref-neg",(flip&refp).sum(),(flip&~refp).sum())
    print("output discrepancy norms pos/neg candidate mean",np.linalg.norm(E[:,positive]),np.linalg.norm(E[:,~positive]))
    print("output discrepancy norms pos/neg reference mean",np.linalg.norm(E[:,refp]),np.linalg.norm(E[:,~refp]))
    print("row-mean correlation to reference",np.corrcoef(m,rm)[0,1])
    print("output discrepancy largest columns",
          sorted(enumerate(np.linalg.norm(E,axis=0)),key=lambda z:-z[1])[:8])
print("reference positive row means",sum(rm>0))
