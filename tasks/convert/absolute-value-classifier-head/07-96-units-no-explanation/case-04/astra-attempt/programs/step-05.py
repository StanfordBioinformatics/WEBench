# WHY: Correct the absolute-value SVD orientation using source weights alone.
import numpy as np, json
S,b,A=(W[k] for k in ("src_W","src_b","src_A"))
B=np.column_stack((S,b))
Bn=B/np.linalg.norm(B,axis=1)[:,None]
G=Bn@Bn.T
pairs=[(j,i) for i in range(128) for j in range(i) if abs(G[i,j])>.9999]
merge=[(i,j) for i,j in pairs if A[:,i]@A[:,j]>0]
designs=json.load(open("/work/designs.json"))
for name,design in designs.items():
    old=np.load("/work/"+name+".npz")
    tensors={key:old[key].copy() for key in ("V","d","C","e")}
    V,d,C,e=(tensors[k] for k in ("V","d","C","e"))
    start=84-len(merge)-2*len(design["exact_cancel"])
    flipped=[]
    residuals=[]
    for k,(i,j) in enumerate(merge):
        p=start+k
        row=np.r_[V[p],d[p]]
        if row@B[i]<0:
            V[p]*=-1
            d[p]*=-1
            C[:,p]*=-1
            flipped.append((i,j))
        oriented=np.r_[V[p],d[p]]
        sign=1 if B[i]@B[j]>=0 else -1
        M=.5*(np.outer(A[:,i],B[i])+np.outer(A[:,j],sign*B[j]))
        residuals.append(np.linalg.norm(M-np.outer(C[:,p],oriented)))
        assert oriented@B[i]>0 and oriented@(sign*B[j])>0
    out="/work/"+name+"_oriented.npz"
    np.savez(out,**tensors)
    print(out,"corrected signs",len(flipped),
          "max output-by-affine tensor residual",max(residuals))
