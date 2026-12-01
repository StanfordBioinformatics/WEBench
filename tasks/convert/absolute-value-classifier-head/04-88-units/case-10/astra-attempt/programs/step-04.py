# WHY: Find possible hinge merges using only output-weight tensors and first/second-moment weight geometry.
import numpy as np
D=np.load("/work/source_arrays.npz"); T=np.load("/work/summaries.npz"); G=np.load("/work/structure.npz")
S=D["src_W"]; b=D["src_b"]; A=D["src_A"]; mu=T["mu"]; cov=T["cov"]
n=np.linalg.norm(S,axis=1); U=np.column_stack([S,b])/n[:,None]; B=.5*A*n[None,:]
on=np.r_[G["on"],82]; off=G["off"]; cancel=G["cancel"]; lab=G["labels"]
skip=set(np.r_[on,off,cancel].tolist())
rows=[]; cols=[]; ids=[]
for k in np.unique(lab):
    g=np.flatnonzero(lab==k)
    if any(int(i) in skip for i in g): continue
    signs=np.sign(S[g]@S[g[0]])
    z=U[g]*signs[:,None]
    c=B[:,g].sum(axis=1)
    tensor=B[:,g]@z
    v=c@tensor/(c@c)
    rows.append(v); cols.append(c); ids.append(g.tolist())
R=np.array(rows); C=np.array(cols).T
H=np.zeros((129,129)); H[:128,:128]=cov+np.outer(mu,mu)
H[:128,128]=mu; H[128,:128]=mu; H[128,128]=1
hc=R@H@R.T; std=np.sqrt(np.diag(hc)); cos=hc/std[:,None]/std[None,:]
ev,evec=np.linalg.eigh(H); root=(evec*np.sqrt(np.maximum(ev,0)))@evec.T
cr=np.linalg.norm(C,axis=0); co=C.T@C/cr[:,None]/cr[None,:]
pairs=[]
for i in range(len(R)):
    for j in range(i+1,len(R)):
        sg=1 if cos[i,j]>=0 else -1
        # Normalize in second-moment metric, then form a weight-tensor merge.
        vi=R[i]/std[i]; vj=sg*R[j]/std[j]
        ai=C[:,i]*std[i]; aj=C[:,j]*std[j]
        cc=ai+aj
        if np.linalg.norm(cc)<1e-10: continue
        mm=np.outer(ai,vi)+np.outer(aj,vj)
        vv=cc@mm/(cc@cc)
        # Triangle/Lipschitz bound from coefficient and input-weight discrepancies.
        bound=(np.linalg.norm(ai)*np.sqrt(max(0,(vi-vv)@H@(vi-vv)))+
               np.linalg.norm(aj)*np.sqrt(max(0,(vj-vv)@H@(vj-vv))))/np.sqrt(12)
        linear_res=np.linalg.norm((mm-np.outer(cc,vv))@root)/np.sqrt(12)
        pairs.append((bound,linear_res,abs(cos[i,j]),co[i,j],i,j))
print("remaining hinge count",len(R))
for p in sorted(pairs)[:45]:
    bd,lr,cs,aco,i,j=p
    print(ids[i],ids[j],"Lipschitz",round(bd,5),"tensor_res",round(lr,5),
          "cos_summary",round(cs,5),"cos_A",round(aco,5))
print("largest summary cosines")
for p in sorted(pairs,key=lambda p:-p[2])[:20]:
    bd,lr,cs,aco,i,j=p
    print(ids[i],ids[j],np.round([bd,lr,cs,aco],5))
np.savez("/work/hinges.npz",R=R,C=C,H=H,on=on,off=off,ids=np.array([g[0] for g in ids]))
