# WHY: Build a prespecified family using weight-only hinge merges and affine factorizations.
import numpy as np
from pathlib import Path
D=np.load('/work/source_arrays.npz'); Q=np.load('/work/input_stats.npz')
Base=np.load('/work/algebraic_base.npz')
S,b,A,c=[D[k] for k in ('src_W','src_b','src_A','src_c')]
mu,cov=Q['mu'],Q['cov']; lo,hi=D['box_lo'],D['box_hi']
ev,E=np.linalg.eigh(cov); R=(E*np.sqrt(ev))@E.T; Ri=(E/np.sqrt(ev))@E.T

def merge(v1,d1,c1,v2,d2,c2,positive_only=False):
    k1=np.r_[v1@R,v1@mu+d1]; k2=np.r_[v2@R,v2@mu+d2]
    align=1. if positive_only else np.sign(k1@k2)
    tensor=np.outer(c1,k1)+np.outer(c2,align*k2)
    U,ss,Z=np.linalg.svd(tensor,full_matrices=False)
    kout=Z[0].copy(); cout=U[:,0]*ss[0]
    if kout@k1<0: kout=-kout; cout=-cout
    vout=kout[:-1]@Ri
    dout=kout[-1]-vout@mu
    return vout,dout,cout,float(np.linalg.norm(ss[1:]))

merges=[('35','61'),('28','37'),('7+92','54+107'),('64','87'),
        ('45','84'),('46','91'),('5','23')]
for aa,bb in merges:
    ids=list(Base['ids']); i=ids.index(aa); j=ids.index(bb)
    ca=Base['C'][:,i]; cb=Base['C'][:,j]
    print('merge',aa,bb,'output cosine',ca@cb/np.linalg.norm(ca)/np.linalg.norm(cb))

configs=[(f'm{r}',r,None,[]) for r in range(8,13)]
configs += [(f'm{r}_corr',r,1.,[]) for r in (8,9,10)]
configs += [('m12_keep18',12,None,[18]),('m12_keep18_97',12,None,[18,97])]
names=[]
for name,r,penalty,retainpos in configs:
    V=Base['V'].copy(); dd=Base['d'].copy(); C=Base['C'].copy()
    ids=list(Base['ids']); B=Base['L'].copy(); g=Base['g'].copy()
    # Merge units 20 and 26 at the ReLU level, so their common inactive side remains zero.
    vv,bd,cc,err=merge(S[20],b[20],.5*A[:,20],S[26],b[26],.5*A[:,26],True)
    V=np.vstack([V,vv]); dd=np.r_[dd,bd]; C=np.c_[C,cc]; ids.append('20&26')
    B+=np.outer(cc,vv); g+=cc*bd
    # Restore selected positive-mean source hinges exactly before compression.
    for i in retainpos:
        V=np.vstack([V,S[i]]); dd=np.r_[dd,b[i]]; C=np.c_[C,.5*A[:,i]]; ids.append(str(i))
        B-=.5*np.outer(A[:,i],S[i]); g-=.5*A[:,i]*b[i]
    number_merges=len(V)-(84-r)
    costs=[]
    for aa,bb in merges[:number_merges]:
        i,j=ids.index(aa),ids.index(bb)
        vv,bd,cc,err=merge(V[i],dd[i],C[:,i],V[j],dd[j],C[:,j])
        keep=np.ones(len(V),bool); keep[[i,j]]=False
        V=np.vstack([V[keep],vv]); dd=np.r_[dd[keep],bd]; C=np.c_[C[:,keep],cc]
        ids=[z for k,z in enumerate(ids) if keep[k]]+[f'({aa},{bb})']
        costs.append(err)
    delta=np.zeros_like(V)
    if penalty is None:
        Hr=Hri=np.eye(12)
    else:
        mm=V@mu+dd; var=np.einsum('ij,jk,ik->i',V,cov,V)
        orient=mm/np.sqrt(mm*mm+var)
        costs_delta=penalty*np.sum(C*C,axis=0)*var/(mm*mm+var)
        design=C*orient
        J=np.eye(12)+(design/costs_delta)@design.T
        w,P=np.linalg.eigh(J)
        Hr=(P/np.sqrt(w))@P.T; Hri=(P*np.sqrt(w))@P.T
    U,sv,Z=np.linalg.svd(Hr@B@R,full_matrices=False)
    Pout=Hri@U[:,:r]; F=(sv[:r,None]*Z[:r])@Ri
    affine=Pout@F; residual=B-affine
    if penalty is not None:
        delta=(design.T/costs_delta[:,None])@np.linalg.solve(J,residual)
        V+=delta; dd-=delta@mu
    lower=np.maximum(F,0)@lo+np.minimum(F,0)@hi
    upper=np.maximum(F,0)@hi+np.minimum(F,0)@lo
    shift=-lower+1+.01*(upper-lower)
    e=g+residual@mu-Pout@shift
    path=f'/work/{name}.npz'
    out=dict(V=np.vstack([V,F]),d=np.r_[dd,shift],C=np.c_[C,Pout],e=e)
    assert out['V'].shape==(84,128)
    np.savez(path,**{k:np.asarray(x,dtype=np.float64) for k,x in out.items()})
    names.append(path)
    print(name,'merges',number_merges,'merge tensor residuals',np.round(costs,5),
          'affine residual',np.linalg.norm(residual@R))
Path('/work/merged_candidate_list.txt').write_text('\n'.join(names))
