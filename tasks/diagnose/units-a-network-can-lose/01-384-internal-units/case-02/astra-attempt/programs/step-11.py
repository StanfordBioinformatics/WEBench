# WHY: Find activation regions intersecting certified-positive superlevel sets, then exclude the remaining live second-layer candidates.
import sys,pickle,numpy as np
from scipy.optimize import linprog
sys.path.insert(0,'/work')
from region_tools import B,R,D,cell_data
from filter_tools import filter_cell
with open('/work/concave_branches.pkl','rb') as f: branches=pickle.load(f)
E,T=R['E'],R['T']; lo,hi=D['lo'],D['hi']
K=np.load('/work/candidates.npz')
ff,fs,ss=[K[k].copy() for k in ['ff','fs','ss']]
rng=np.random.default_rng(2331)
for c,j in enumerate([0,19,120,141,171],start=20):
    bits,best=max(branches[j],key=lambda z:z[1])
    pos=np.flatnonzero(E[j]>0); neg=np.flatnonzero(E[j]<0)
    threshold=best/2
    f=T[j].copy()
    if len(pos): f+=(E[j,pos]*np.array(bits))@B[pos]
    n=12+len(neg)+1
    aa=[]; bb=[]
    for q,g in enumerate(neg):
        row=np.zeros(n); row[:12]=B[g,:12]; row[12+q]=-1
        aa.append(row); bb.append(-B[g,-1])
    row=np.r_[-f[:12],-E[j,neg],0]
    aa.append(row); bb.append(f[-1]-threshold)
    for q in range(12):
        row=np.zeros(n); row[q]=1; row[-1]=hi[q]-lo[q]
        aa.append(row); bb.append(hi[q])
        row=np.zeros(n); row[q]=-1; row[-1]=hi[q]-lo[q]
        aa.append(row); bb.append(-lo[q])
    signs=np.zeros(len(B),int)
    norm=np.maximum(np.sum(abs(B[:,:12]),axis=1),1)
    def signrow(g,s):
        row=np.zeros(n); row[:12]=-s*B[g,:12]; row[-1]=norm[g]
        return row,s*B[g,-1]
    for g,bit in zip(pos,bits):
        signs[g]=2*bit-1
        row,rhs=signrow(g,signs[g]); aa.append(row); bb.append(rhs)
    bounds=[(None,None)]*12+[(0,None)]*len(neg)+[(0,None)]
    for g in rng.permutation(len(B)):
        if signs[g]: continue
        pref=int(rng.choice([-1,1]))
        for s in [pref,-pref]:
            row,rhs=signrow(g,s)
            res=linprog(np.r_[np.zeros(n-1),-1.],A_ub=np.vstack([aa,row]),
                        b_ub=np.r_[bb,rhs],bounds=bounds,method='highs')
            if res.success and res.x[-1]>1e-9:
                signs[g]=s; aa.append(row); bb.append(rhs)
                break
        assert signs[g]!=0
    active,H,G,lows,ups,kinks=cell_data(signs)
    cell=dict(signs=signs,active=active,H=H,G=G,lows=lows,ups=ups,kinks=kinks)
    np.savez(f'/work/cell_{c}.npz',**cell)
    ff,fs,ss=filter_cell(cell,ff,fs,ss)
    print('target row',j,'cell',c,'positive upper optimum',ups[j],
          'kinks',kinks.tolist(),'remaining',ff.sum(),fs.sum(),ss.sum())
np.savez('/work/candidates.npz',ff=ff,fs=fs,ss=ss)
print('remaining second sets (local indices)',np.argwhere(ss).tolist())
