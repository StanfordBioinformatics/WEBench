# WHY: Derive exact first-layer identities and affine box bounds from weights only.
import numpy as np
import sympy as sp
D = np.load("/work/source_arrays.npz")
W1,b1,W2,b2,W3,b3,V,c = [D[k] for k in
    ["src_W1","src_b1","src_W2","src_b2","src_W3","src_b3","src_V","src_c"]]
lo,hi=D["box_lo"],D["box_hi"]
low=np.minimum(W1*lo,W1*hi).sum(axis=1)+b1
high=np.maximum(W1*lo,W1*hi).sum(axis=1)+b1
print("First preactivation box bounds:")
print(np.column_stack((low,high)))
# Canonical crossing forms have first nonzero slope coefficient +1.
forms=[]; descriptions=[]; Hlin=np.zeros((14,5)); hc=np.zeros(14)
terms=[]
for i,(a,b,l,u) in enumerate(zip(W1,b1,low,high)):
    if l>=0:
        Hlin[i]=a; hc[i]=b
        descriptions.append((i,"active"))
    elif u<=0:
        descriptions.append((i,"inactive"))
    else:
        s=a[np.flatnonzero(a)[0]]
        f=np.r_[a,b]/s
        idx=next((j for j,q in enumerate(forms) if np.array_equal(f,q)),None)
        if idx is None: idx=len(forms); forms.append(f)
        terms.append((i,idx,abs(s)/2))
        Hlin[i]=a/2; hc[i]=b/2
        descriptions.append((i,"crossing",idx,s))
F=np.array(forms)
H=np.zeros((14,len(F)+5))
for i,j,v in terms:H[i,j]=v
H[:,len(F):]=Hlin
M2=W2@H; d2=W2@hc+b2
print("Unit classification",descriptions)
print("Canonical forms [slopes,bias]:\n",F)
print("h1 = H*[abs(forms),x]+hc:\n",H,"\n",hc)
print("Second preacts M2*q1+d2:\n",M2,"\n",d2)
print("rank M2 =",np.linalg.matrix_rank(M2))
print("rowspace pivot rows =",sp.Matrix(M2.T).rref()[1])
np.savez("/work/reduction1.npz",F=F,H=H,hc=hc,M2=M2,d2=d2,
         lo=lo,hi=hi)
