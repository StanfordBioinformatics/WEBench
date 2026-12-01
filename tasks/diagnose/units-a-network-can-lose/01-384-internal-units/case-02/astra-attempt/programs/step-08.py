# WHY: Construct full-dimensional first-layer activation regions by LP splitting, then locate visible second-layer kinks.
import numpy as np
from scipy.optimize import linprog
from pathlib import Path
code = r'''
import numpy as np
from scipy.optimize import linprog
D=np.load('/work/source_arrays.npz')
R=np.load('/work/reduced.npz')
F=np.c_[D['W1'],D['b1']]
B=R['base']
C=D['W2']; v=D['W3'].ravel()
lo,hi=D['lo'],D['hi']
def make_cell(preferred,order=None):
    # Sequentially split the box by first-layer hyperplanes.
    # A margin LP guarantees that the selected branch has nonempty interior.
    if order is None: order=np.arange(len(B))
    a=[]; b=[]; signs=np.zeros(len(B),int)
    norm=np.maximum(np.sum(abs(B[:,:12]),axis=1),1)
    widths=hi-lo
    a0=np.vstack([np.c_[np.eye(12),widths],np.c_[-np.eye(12),widths]])
    b0=np.r_[hi,-lo]
    last_margin=None
    for g in order:
        s=int(preferred[g])
        row=np.r_[-s*B[g,:12],norm[g]]
        rr=linprog(np.r_[np.zeros(12),-1.],A_ub=np.vstack([a0,np.array(a).reshape(-1,13),row]),
                   b_ub=np.r_[b0,b,s*B[g,-1]],bounds=[(None,None)]*12+[(0,None)],method='highs')
        if not rr.success or rr.x[-1]<1e-8:
            s=-s; row=np.r_[-s*B[g,:12],norm[g]]
            rr=linprog(np.r_[np.zeros(12),-1.],A_ub=np.vstack([a0,np.array(a).reshape(-1,13),row]),
                       b_ub=np.r_[b0,b,s*B[g,-1]],bounds=[(None,None)]*12+[(0,None)],method='highs')
            assert rr.success and rr.x[-1]>1e-10
        a.append(row); b.append(s*B[g,-1]); signs[g]=s
        last_margin=rr.x[-1]
    return signs,last_margin
def cell_data(signs):
    active=R['scales']*signs[R['gids']]>0
    H=F*active[:,None]
    G=C@H; G[:,-1]+=D['b2']
    au=-signs[:,None]*B[:,:12]; bu=signs*B[:,-1]
    lows=[]; ups=[]
    for row in G:
        r1=linprog(row[:12],A_ub=au,b_ub=bu,bounds=list(zip(lo,hi)),method='highs')
        r2=linprog(-row[:12],A_ub=au,b_ub=bu,bounds=list(zip(lo,hi)),method='highs')
        assert r1.success and r2.success
        lows.append(r1.fun+row[-1]); ups.append(-r2.fun+row[-1])
    lows=np.array(lows); ups=np.array(ups)
    # Only retain kink planes with a nonzero aggregate output slope jump.
    kinks=[]
    for j in np.flatnonzero((lows < -1e-6)&(ups > 1e-6)):
        p=np.argmax(abs(G[j,:12]))
        same=np.all(G*G[j,p]==G[:,p,None]*G[j],axis=1)
        jump=np.sum(v[same]*abs(G[same,p]))
        if jump!=0: kinks.append(j)
    return active,H,G,lows,ups,np.array(kinks,int)
'''
Path('/work/region_tools.py').write_text(code)
exec(code)
rng=np.random.default_rng(1407)
stats=[]
for c in range(4):
    pref=rng.choice([-1,1],len(B))
    order=rng.permutation(len(B))
    signs,margin=make_cell(pref,order)
    active,H,G,lows,ups,kinks=cell_data(signs)
    np.savez(f'/work/cell_{c}.npz',signs=signs,active=active,H=H,G=G,lows=lows,ups=ups,kinks=kinks)
    print('cell',c,'interior margin',margin,'active first',sum(active),'visible kinks',kinks.tolist())
