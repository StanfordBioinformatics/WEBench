# WHY: Compare weight-only angular metrics under fixed anisotropic transformations; no inputs or activations are evaluated.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
ar=A+D[4][0]/1.55; br=B+D[4][1]/1.55
v=np.linalg.svd(D[4][0],full_matrices=False)[2][0]
if v[:-1].mean()<0: v=-v
def directional_gram(a,c,v):
    na=np.linalg.norm(a,axis=1); nc=np.linalg.norm(c,axis=1)
    rs=na[:,None]*nc[None,:]
    r=np.clip(a@c.T/np.maximum(rs,1e-30),-1,1)
    p=np.clip((a@v)/np.maximum(na,1e-30),-1,1)[:,None]
    q=np.clip((c@v)/np.maximum(nc,1e-30),-1,1)[None,:]
    root=lambda t: np.sqrt(np.maximum(0,1-t*t))
    return rs*(r/4+(r*(np.arcsin(r)+np.arcsin(p)+np.arcsin(q))
                        +root(r)+q*root(p)+p*root(q))/(2*np.pi))
def transform(a,scale):
    return a+(scale-1)*np.outer(a@v,v)
groups=[list(range(12)),[0,1,3,4],[2,7,8,10],[5,6,9,11]]
for scale in [1,4,8,12,16,24]:
    ref=transform(ar,scale); k22=directional_gram(ref,ref,v)
    print("\nDIRECTIONAL SCALE",scale)
    for j in [-1]+list(range(10)):
        a,b=(A,B) if j==-1 else (A+D[j][0],B+D[j][1])
        a=transform(a,scale)
        k11=directional_gram(a,a,v);k12=directional_gram(a,ref,v)
        cs=[]
        for ids in groups:
            p=np.eye(len(ids))-np.ones((len(ids),len(ids)))/len(ids)
            x=p@b[ids,:-1]; y=p@br[ids,:-1]
            xx=np.trace(x@k11@x.T);yy=np.trace(y@k22@y.T);xy=np.trace(x@k12@y.T)
            cs.append(xy/np.sqrt(max(xx*yy,1e-30)))
        print(j,np.array(cs))
