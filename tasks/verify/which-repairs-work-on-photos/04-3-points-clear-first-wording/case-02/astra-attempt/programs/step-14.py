# WHY: Compute analytic weight-kernel distances, using no samples or network execution.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
F=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A,B=F["A"],F["B"]; H1,H2=R["A"],R["B"]
As=[H1,A]+[A+F[f"D{j}_1"] for j in range(10)]
Bs=[H2,B]+[B+F[f"D{j}_2"] for j in range(10)]
Bs=[b-b.mean(axis=0) for b in Bs]
def arc_kernel(x,y,M):
    dot=x@M@y.T
    nx=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",x,M,x),1e-30))
    ny=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",y,M,y),1e-30))
    norm=nx[:,None]*ny[None,:]
    c=np.clip(dot/norm,-1,1)
    k=norm*(np.sqrt(np.maximum(0,1-c*c))+(np.pi-np.arccos(c))*c)/(2*np.pi)
    out=np.empty((129,129))
    out[:128,:128]=k
    out[:128,128]=nx/np.sqrt(2*np.pi)
    out[128,:128]=ny/np.sqrt(2*np.pi)
    out[128,128]=1
    return out
I=np.eye(129)
_,_,v=np.linalg.svd(F["D7_1"],full_matrices=False)
q=v[0]
metrics={"identity":I, "common_10":I+10*np.outer(q,q), "common_100":I+100*np.outer(q,q)}
# Backbone row-Gram metric: an algebraic channel-similarity matrix.
C6=W["conv6_w"].reshape(128,-1)
C6=C6/np.linalg.norm(C6,axis=1,keepdims=True)
gram=np.clip(C6@C6.T,-1,1)
arc=(np.sqrt(np.maximum(0,1-gram*gram))+(np.pi-np.arccos(gram))*gram)/np.pi
for name,mat in [("conv6_gram",gram),("conv6_arc",arc)]:
    m=np.eye(129);m[:128,:128]=mat
    metrics[name]=m
for name,M in metrics.items():
    norm0=np.trace(Bs[0]@arc_kernel(As[0],As[0],M)@Bs[0].T)
    vals=[]
    for a,b in zip(As[1:],Bs[1:]):
        n=np.trace(b@arc_kernel(a,a,M)@b.T)
        cross=np.trace(b@arc_kernel(a,As[0],M)@Bs[0].T)
        dist=np.sqrt(max(0,n+norm0-2*cross)/norm0)
        cos=cross/np.sqrt(n*norm0)
        vals.append((dist,cos,np.sqrt(n/norm0)))
    print("\n",name,"(source, then candidates 0..9): (distance, cosine, norm ratio)")
    print(np.array(vals))
