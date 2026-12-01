# WHY: Project head weights away from frozen-trunk weight directions, then compare weight-only merge signatures.
import numpy as np, itertools
a=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
cw=np.asarray(W["conv6_w"]).reshape(128,-1)
cb=np.asarray(W["conv6_b"]); q=np.asarray(W["attn_q"])
u,s,_=np.linalg.svd(cw,full_matrices=False)
groups=[[0,1,5,11],[2,3,7,8],[4,6,9,10]]
vc=v-v.mean(1,keepdims=True)
ds={j:4*vc[j]-vc[g].sum(0) for g in groups for j in g}
r=a.mean(1); n=v.std(0)
base=np.column_stack([np.ones(128),n,n*n,v.mean(0),np.linalg.norm(a-r[:,None],axis=1)])
Q=np.linalg.qr(base)[0]
def resid(z): return z-Q@(Q.T@z)
cand=[x for x in itertools.product(*[[-1]+g for g in groups]) if x!=(-1,-1,-1)]
D=np.array([sum((ds[t] for t in x if t!=-1),np.zeros(128)) for x in cand])
DR=resid(D.T).T
specs=[("none",np.empty((128,0))),("q",q[:,None]),("bias",cb[:,None]),
       ("q+bias",np.column_stack([q,cb]))]
for k in [1,2,4,8,16,24,32]:
    specs.append((f"conv6 PCs {k}",u[:,:k]))
    specs.append((f"q+bias+PCs {k}",np.column_stack([q,cb,u[:,:k]])))
for label,z in specs:
    direction=np.ones(128)
    if z.shape[1]:
        direction-=z@np.linalg.lstsq(z,direction,rcond=None)[0]
    retained=np.sum(direction)/128
    stat=a@direction/np.sum(direction)
    rs=resid(stat)
    corr=(DR@rs)/(np.linalg.norm(DR,axis=1)*np.linalg.norm(rs))
    idx=np.argsort(corr)[-4:][::-1]
    x=np.column_stack([base,ds[0],ds[8],ds[10]])
    cf=np.linalg.lstsq(x,stat,rcond=None)[0][-3:]
    print(label,"retained",round(retained,3),"A0/B8/C10 coeff",np.round(cf,4))
    print([(cand[j],round(float(corr[j]),4)) for j in idx])
