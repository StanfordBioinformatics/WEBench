# WHY: Obtain full-dimensional positive activation-region certificates and exclude all remaining second-layer pair cancellations symbolically.
import numpy as np, json
from scipy.optimize import linprog
from scipy import sparse
from pathlib import Path
code=r'''
import numpy as np
from scipy.optimize import linprog
from scipy import sparse
def positive_region(D,T,cert):
    Z=T['Z'];N=len(Z)
    qa=np.array(cert['qa']);neg=np.array(cert['neg']);qn=np.array(cert['qn'])
    m=len(neg);threshold=2**-16;delta=min(1.,cert['lower_max']/2)
    A0=sparse.hstack([sparse.csr_matrix(Z[neg,:12]),-sparse.eye(m),sparse.csr_matrix((m,1))],format='csr')
    b0=-Z[neg,12]
    apos=sparse.csr_matrix(np.r_[-qa[:12],-qn,0.][None,:])
    A0=sparse.vstack([A0,apos],format='csr');b0=np.r_[b0,qa[12]-delta]
    AX=np.c_[np.r_[np.eye(12),-np.eye(12)],np.ones(24)]
    bx=np.r_[D['hi'],-D['lo']]
    bounds=list(zip(D['lo'],D['hi']))+list(zip(np.zeros(m),T['ZU'][neg]))+[(0,.1)]
    c=np.r_[np.zeros(12+m),-1.]
    signs=np.zeros(N,dtype=bool)
    def solve(ar,br):
        AX1=np.r_[AX,ar[None,:]]
        sparseAX=sparse.hstack([sparse.csr_matrix(AX1[:,:12]),sparse.csr_matrix((len(AX1),m)),sparse.csr_matrix(AX1[:,12,None])])
        AA=sparse.vstack([A0,sparseAX],format='csr');bb=np.r_[b0,bx,br]
        lp=linprog(c,A_ub=AA,b_ub=bb,bounds=bounds,method='highs')
        return lp.x[-1] if lp.success else -np.inf
    for g in range(N):
        ar=np.r_[-Z[g,:12],1.];br=Z[g,12]
        val=solve(ar,br);preferred=True
        if val<threshold:
            ar2=np.r_[Z[g,:12],1.];br2=-Z[g,12]
            val2=solve(ar2,br2)
            if val2>val:val=val2;ar=ar2;br=br2;preferred=False
        if val<=1e-9:raise RuntimeError(('No strict positive cell',cert['row'],g,val))
        AX=np.r_[AX,ar[None,:]];bx=np.r_[bx,br];signs[g]=preferred
    H=T['Qa']+T['Qn'][:,signs]@Z[signs]
    print('positive cell row',cert['row'],'strict margin',val,'preactivation lower bound',delta)
    return dict(signs=signs,H=H,target=cert['row'],margin=val,positive_bound=delta)
'''
Path('/work/positive_cert.py').write_text(code)
import sys
sys.path.insert(0,'/work')
from positive_cert import positive_region
D=np.load('/work/source_arrays.npz');T=np.load('/work/canonical.npz');K=np.load('/work/second_candidates.npz')
unresolved=K['unresolved'].copy();cert_region=K['cert_region'].copy();maxima=K['maxima'].copy()
v=D['W3'].ravel();Z=T['Z']
certs=json.load(open('/work/positive_lowerbounds.json'))
for ci,cert in enumerate(certs):
    if not unresolved[cert['row']]:continue
    R=positive_region(D,T,cert);rid=100+ci
    np.savez(f'/work/region{rid}.npz',**R)
    H=R['H'];signs=R['signs'];sg=1-2*signs.astype(int)
    G=np.rint(H*8192).astype(np.int64)*np.rint(v*16).astype(np.int64)[:,None]
    mapping={}
    for j,row in enumerate(G):mapping.setdefault(row.tobytes(),[]).append(j)
    newly=[]
    for j in np.flatnonzero(unresolved):
        matches=[k for k in mapping.get((-G[j]).tobytes(),[]) if k!=j and v[k]*v[j]<0]
        if matches:
            print('potential weighted-affine match',j,matches);continue
        res=linprog(-H[j,:12],A_ub=sg[:,None]*Z[:,:12],b_ub=-sg*Z[:,12],
                    bounds=list(zip(D['lo'],D['hi'])),method='highs')
        val=H[j,12]-res.fun if res.success else -np.inf
        maxima[j]=max(maxima[j],val)
        if val>1e-7:unresolved[j]=False;cert_region[j]=rid;newly.append(int(j))
    print('new exclusions',newly,'remaining',np.flatnonzero(unresolved).tolist())
    np.savez('/work/second_candidates.npz',unresolved=unresolved,cert_region=cert_region,maxima=maxima,dead=K['dead'],cancel=K['cancel'])
