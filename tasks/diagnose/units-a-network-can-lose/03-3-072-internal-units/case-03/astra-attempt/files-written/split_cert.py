
import numpy as np
from scipy.optimize import linprog
def split_region(D,T,priority,focus=None,threshold=2**-12):
    Z=T['Z'];N=len(Z)
    A=np.c_[np.r_[np.eye(12),-np.eye(12)],np.ones(24)]
    b=np.r_[D['hi'],-D['lo']]
    objective=np.r_[np.zeros(12),-1.]
    bounds=[(None,None)]*12+[(0,.1)]
    weights=np.zeros(N)
    counts=np.zeros(N,dtype=int)
    for i in np.flatnonzero(priority):
        weights[T['gid'][i]]+=1 if T['scales'][i]>0 else -1
        counts[T['gid'][i]]+=1
    order=list(np.argsort(-counts,kind='stable'))
    if focus is not None:
        g=int(T['gid'][focus]);order.remove(g);order.insert(0,g)
        weights[g]=1 if T['scales'][focus]>0 else -1
    signs=np.zeros(N,dtype=bool)
    for g in order:
        preferred=bool(weights[g]>=0)
        sg=-1 if preferred else 1
        ar=np.r_[sg*Z[g,:12],1.]
        br=-sg*Z[g,12]
        lp=linprog(objective,A_ub=np.r_[A,ar[None,:]],b_ub=np.r_[b,br],bounds=bounds,method='highs')
        val=lp.x[-1] if lp.success else -np.inf
        if val<threshold:
            ar2=np.r_[-sg*Z[g,:12],1.];br2=sg*Z[g,12]
            lp2=linprog(objective,A_ub=np.r_[A,ar2[None,:]],b_ub=np.r_[b,br2],bounds=bounds,method='highs')
            val2=lp2.x[-1] if lp2.success else -np.inf
            if val2>val:
                preferred=not preferred;ar,br=ar2,br2;val=val2
        if val<=1e-9:raise RuntimeError('Cell lost strict interior')
        A=np.r_[A,ar[None,:]];b=np.r_[b,br];signs[g]=preferred
    H=T['Qa']+T['Qn'][:,signs]@Z[signs]
    print('full cell margin',val,'priority active',np.count_nonzero(priority & ((T['scales']>0)==signs[T['gid']])))
    # A positive optimum is a certificate of a strict, noncancelled original kink.
    for target in range(1536):
        if target in (42,230,684,1299,1444):continue
        lp=linprog(objective,A_ub=A,b_ub=b,A_eq=np.r_[H[target,:12],0][None,:],
                   b_eq=[-H[target,12]],bounds=bounds,method='highs')
        margin=lp.x[-1] if lp.success else 0
        if margin>1e-7:
            print('certified kink',target,'margin',margin)
            return dict(signs=signs,H=H,target=target,margin=margin)
    print('No strict kink found in this cell')
    return None
