# WHY: Optimize the concave layer-2 row expressions over the full box by epigraph LP, obtaining bounds and witness candidates without pointwise network runs.
import numpy as np,pickle
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from collections import Counter
log,K,G,S=pickle.load(open('/work/algebra.pkl','rb'))
m=len(log[2]['hi'])-17
F=[]
for g in range(m):
    i=np.flatnonzero((K['A'][0]==2)&(G['A'][0]==g))[0]
    F.append(np.array(log[1]['Z']['A'][i],float)/(log[1]['zd']*S['A'][0,i]))
F=np.array(F)
P=csr_matrix(np.c_[F[:,1:],-np.eye(m)])
q=-F[:,0]
bounds=[(-1,1)]*16+[(0,None)]*m
groups={}
unmatched=set(G['A'][1,K['A'][1]==2])^set(G['B'][1,K['B'][1]==2])
for N in 'AB':
    for i in np.flatnonzero(K[N][1]==2):
        g=int(G[N][1,i])
        if g in groups: continue
        a=np.array(log[2]['Z'][N][i],float)/(log[2]['zd']*S[N][1,i])
        if np.any(a[17:]>0): continue
        lp=linprog(-a[1:],A_ub=P,b_ub=q,bounds=bounds,method='highs')
        assert lp.success
        mx=a[0]-lp.fun
        groups[g]=(N,i,mx,mx/a[0],lp.x[:16])
print("LP rows",len(groups),"unmatched",len(unmatched))
for tag,ids in [('unmatched',[g for g in groups if g in unmatched]),('matched',[g for g in groups if g not in unmatched])]:
    print(tag,"# positive maxima",sum(groups[g][2]>1e-8 for g in ids),"maxima distribution",np.percentile([groups[g][2] for g in ids],[0,10,50,90,100]))
    print("top relative maxima (g,N,row,abs,relative):")
    for g in sorted(ids,key=lambda g:groups[g][3],reverse=True)[:10]:
        print(g,groups[g][:4])
with open('/work/lp-groups.pkl','wb') as f: pickle.dump(groups,f)
