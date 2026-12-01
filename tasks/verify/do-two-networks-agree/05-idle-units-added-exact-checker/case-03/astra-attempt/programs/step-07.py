# WHY: Inspect full-domain symbolic bounds and downstream weight coefficients
# for the unmatched units; this is algebraic analysis, not point evaluation.
import numpy as np, pickle, collections
from fractions import Fraction
R=pickle.load(open("/work/symbolic.pkl","rb"))
res=pickle.load(open("/work/l2_residuals.pkl","rb"))
h=R["history"][1]
for i,j,dist,ratio,nz,key in res["records"][:12]:
    print("\nPAIR",i,j,"ratio",ratio)
    for n,k in [("A",i),("B",j)]:
        z=h["Z"][n][k]
        den=h["den"]
        lo,hi=h["bounds"][n][k]
        vals=[Fraction(int(v),den) for v in z]
        print(n,"kind/group",h["unitdata"][n][k][:2],
              "bounds",float(Fraction(lo,den)),float(Fraction(hi,den)),
              "const",vals[0],"x L1",sum(abs(v) for v in vals[1:17]),
              "g signs",collections.Counter(np.sign(float(v)) for v in vals[17:]))
        print("x terms",[(idx,str(v)) for idx,v in enumerate(vals[1:17]) if v])
        print("g coefficients",[(idx,str(v)) for idx,v in enumerate(vals[17:]) if v][:10])
    a,b=h["Z"]["A"][i],h["Z"]["B"][j]
    q=Fraction(ratio)
    delta=[(h["labels"][k],str((Fraction(int(v))-q*int(w))/h["den"]))
           for k,(v,w) in enumerate(zip(a,b)) if Fraction(int(v))-q*int(w)]
    print("raw residual",delta)
print("\nLayer 2 bounds summary")
for n in "AB":
    rows=[]
    for i,(lo,hi) in enumerate(h["bounds"][n]):
        if h["unitdata"][n][i][0]==2:
            rows.append((float(Fraction(lo,h["den"])),float(Fraction(hi,h["den"]))))
    print(n,np.quantile(np.array(rows),[0,.1,.5,.9,1],axis=0))
