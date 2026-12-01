# WHY: Exact weight algebra and box bounds identify a compressed absolute-value representation.
import numpy as np, sympy as sp
D=np.load("/work/source_arrays.npz")
M=[sp.Matrix(D[f"src_W{i}"]).applyfunc(sp.Rational) for i in range(1,4)]
b=[sp.Matrix(D[f"src_b{i}"]).applyfunc(sp.Rational) for i in range(1,4)]
lo=D["box_lo"]; hi=D["box_hi"]
T=[]; labels=[]; H=sp.zeros(14,13) # provisional [abs forms, x, constant] built below
aff=[]; groups=[]; mapping=[]
for i in range(14):
    a=np.array(M[0][i,:],float).ravel(); q=float(b[0][i])
    lower=np.maximum(a,0)@lo+np.minimum(a,0)@hi+q
    upper=np.maximum(a,0)@hi+np.minimum(a,0)@lo+q
    if lower>=0:
        mapping.append(("aff",None,None)); aff.append(i)
    elif upper<=0:
        mapping.append(("zero",None,None))
    else:
        row=list(M[0][i,:])+[b[0][i]]
        first=next(v for v in row if v!=0)
        normalized=tuple(v/first for v in row)
        if normalized not in groups: groups.append(normalized)
        mapping.append(("abs",groups.index(normalized),first))
    print("layer1",i,"bounds",lower,upper,"map",mapping[-1])
q=len(groups)
H=sp.zeros(14,q+6)
for i,(kind,j,s) in enumerate(mapping):
    if kind=="aff":
        for t in range(5): H[i,q+t]=M[0][i,t]
        H[i,-1]=b[0][i]
    elif kind=="abs":
        H[i,j]=abs(s)/2
        for t in range(5): H[i,q+t]=M[0][i,t]/2
        H[i,-1]=b[0][i]/2
F=M[1]*H
F[:,-1]+=b[1]
syms=sp.symbols(" ".join([f"a{j}" for j in range(q)]+[f"x{j}" for j in range(5)]+["ONE"]))
print("abs forms")
for j,g in enumerate(groups): print(j,g)
print("second-layer preactivations, a_j = abs(form_j)")
for i in range(13): print(i,sp.expand((F*sp.Matrix(syms))[i]))
print("rank nonconstant F",F[:,:-1].rank(),"rank including constant",F.rank())
print("rank linear component",F[:,q:q+5].rank())
np.savez("/work/algebra1.npz", T1=np.array(groups,float)[:,:5],
         d1=np.array(groups,float)[:,5], H1=np.array(H,float), F2=np.array(F,float))
