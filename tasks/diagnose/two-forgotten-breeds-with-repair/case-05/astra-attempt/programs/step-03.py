# WHY: Examine adjacent-layer Gram matrices and class-direction alignment for signs of a localized fine-tune.
import numpy as np
z=np.load("/work/original.npz")
c=np.load("/work/contractions.npz")
U=z["conv5_w"].reshape(128,-1)
V=z["conv6_w"][:,:,:,0]
Vs=V.sum(axis=2)
G5=U@U.T
G6=np.einsum("oik,ojk->ij",V,V)
G6s=Vs.T@Vs
D=c["D"]
E=c["E"]
Es=E.sum(axis=2)
def corr(a,b):
    ix=np.triu_indices(len(a),1)
    return np.corrcoef(a[ix],b[ix])[0,1]
def corgram(g):
    d=np.sqrt(np.diag(g))
    return g/np.outer(d,d)
print("offdiag Gram correlations",corr(G5,G6),corr(corgram(G5),corgram(G6)),
      corr(G5,G6s),corr(corgram(G5),corgram(G6s)))
for gname,g in [("G5",G5),("G6",G6),("G6sum",G6s)]:
    ev,Q=np.linalg.eigh(g)
    print(gname,"top eigenvalues",np.round(ev[-15:][::-1],4))
    for k in [2,4,8,12,24]:
        q=Q[:,-k:]
        frac=np.sum((Es@q)**2,axis=1)/np.sum(Es**2,axis=1)
        print("top",k,"class fractions",np.round(frac,3))
print("class Rayleigh ratios by spatial mode")
for mode,e in [("sum",Es),("center",E[:,:,3]),("all",E)]:
    if e.ndim==2:
        a=np.einsum("ji,ik,jk->j",e,G5,e)
        b=np.einsum("ji,ik,jk->j",e,G6,e)
        n=np.sum(e*e,axis=1)
    else:
        a=np.einsum("jit,ik,jkt->j",e,G5,e)
        b=np.einsum("jit,ik,jkt->j",e,G6,e)
        n=np.sum(e*e,axis=(1,2))
    print(mode,"G5",np.round(a/n,3),"G6",np.round(b/n,3),"ratio",np.round(a/b,3))
print("head row means",np.round(z["fc2_w"].mean(axis=1),5))
print("conv5 biases",np.round(z["conv5_b"],3))
np.savez("/work/grams.npz",G5=G5,G6=G6,G6s=G6s)
