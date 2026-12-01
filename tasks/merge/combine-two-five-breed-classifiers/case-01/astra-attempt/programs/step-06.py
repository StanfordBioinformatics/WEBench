# WHY: Add weight-only cluster refinement and sparse convex reconstruction; no EXECUTE results are read.
from pathlib import Path
p=Path('/work/merge_weights.py').read_text()
start=p.index('def cluster(')
end=p.index('\ndef make(',start)
new=r'''
def cluster(w,b,g,out,k,importance=True,softness=.3,refine=True):
    from itertools import combinations
    n=np.sqrt(np.maximum(np.diag(g),1e-16))
    cos=g/n[:,None]/n[None,:]
    q=np.maximum(out**2*n**2,1e-15) if importance else np.ones(len(w))
    coeff=np.diag(q)
    members=[[i] for i in range(len(w))]
    H=coeff@cos@coeff.T
    while len(members)>k:
        diag=np.maximum(np.diag(H),0)
        cost=2*(np.sqrt(diag[:,None])+np.sqrt(diag[None,:])
                -np.sqrt(np.maximum(diag[:,None]+diag[None,:]+2*H,0)))
        np.fill_diagonal(cost,np.inf)
        i,j=np.unravel_index(np.argmin(cost),cost.shape)
        if i>j: i,j=j,i
        coeff[i]+=coeff[j]
        members[i]+=members[j]
        coeff=np.delete(coeff,j,0)
        members.pop(j)
        H=coeff@cos@coeff.T
    if refine:
        for it in range(40):
            den=np.sqrt(np.maximum(np.diag(H),1e-20))
            score=cos@coeff.T/den[None,:]
            assign=np.argmax(score,axis=1)
            # Keep at least one original row in every prototype.
            for j in range(k):
                if np.sum(assign==j)==0:
                    sizes=np.bincount(assign,minlength=k)
                    candidates=np.flatnonzero(sizes[assign]>1)
                    i=candidates[np.argmax(score[candidates,j]-score[candidates,assign[candidates]])]
                    assign[i]=j
            nc=np.zeros_like(coeff)
            nc[assign,np.arange(len(w))]=q
            if np.array_equal(nc,coeff): break
            coeff=nc
            H=coeff@cos@coeff.T
        members=[np.flatnonzero(assign==j).tolist() for j in range(k)]
    den=np.sqrt(np.maximum(np.diag(H),1e-20))
    C=coeff/n[None,:]/den[:,None]
    nw=np.einsum('ki,i...->k...',C,w)
    nb=C@b
    basis=coeff/den[:,None]
    G=basis@cos@basis.T
    corr=cos@basis.T
    codes=np.zeros((len(w),k))
    for i in range(len(w)):
        j=np.argmax(corr[i])
        codes[i,j]=1.
        if softness is not None:
            ids=np.argsort(corr[i])[-4:]
            best=np.inf
            best_ids=None
            best_a=None
            # Exact tiny convex-QP solution by enumerating its possible active sets.
            for num in range(1,5):
                for sub in combinations(ids,num):
                    sub=np.array(sub)
                    h=G[np.ix_(sub,sub)]+1e-10*np.eye(num)
                    linear=(1+softness)*corr[i,sub]
                    K=np.block([[h,np.ones((num,1))],[np.ones((1,num)),np.zeros((1,1))]])
                    sol=np.linalg.solve(K,np.r_[linear,1.])[:num]
                    if sol.min() < -1e-9: continue
                    val=sol@h@sol-2*linear@sol
                    if val<best:
                        best=val; best_ids=sub; best_a=sol
            codes[i]=0
            codes[i,best_ids]=np.maximum(best_a,0)
    rec=n[:,None]*codes
    fidelity=np.sum(codes*corr,axis=1)
    error=1+np.einsum('ik,kl,il->i',codes,G,codes)-2*fidelity
    print('  cluster',len(w),'->',k,
          'cos fidelity',np.round(np.quantile(fidelity,[0,.1,.5,.9,1]),3),
          'relative squared weight error',round(float(q@error/q.sum()),4),
          'mean code support',round(float((codes>1e-8).sum()/len(w)),2))
    return nw,nb,rec,C,members
'''
p=p[:start]+new+p[end:]
p=p.replace("def make(name,metric='smooth',importance=True,prune=True,length=1.2,poly=.5):",
"""def make(name,metric='smooth',importance=True,prune=True,length=1.2,poly=.5,
         softness=.3,center_kernel=False,refine=True):""")
p=p.replace('cluster(w,b,g,out,k,importance)',
            'cluster(w,b,g,out,k,importance,softness,refine)')
p=p.replace("ch=poly*((1+corr)/2)**2*nn[:,None]*nn[None,:]",
"""if center_kernel:
                ch=poly*(2*corr+corr*corr)/3*nn[:,None]*nn[None,:]
            else:
                ch=poly*((1+corr)/2)**2*nn[:,None]*nn[None,:]""")
p=p[:p.index("if __name__=='__main__':")]+r'''
if __name__=='__main__':
    make('merge_refined',softness=None)
    make('merge_sparse',softness=.3)
    make('merge_centered',softness=.3,center_kernel=True)
    make('merge_diag_sparse',metric='smooth_diag',softness=.3)
'''
Path('/work/merge_refined.py').write_text(p)
exec(compile(p,'/work/merge_refined.py','exec'))
