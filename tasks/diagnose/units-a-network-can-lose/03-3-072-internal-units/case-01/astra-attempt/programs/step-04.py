# WHY: Detect exact second-layer proportionalities and sign-definite hinge combinations from weights.
import numpy as np, pickle
from collections import Counter, defaultdict
with open('/work/reduced.pkl','rb') as f: s=pickle.load(f)
R=np.column_stack([s['D'],s['T']])
Q=np.abs(W['W3'][0])[:,None]*R
raw=np.abs(W['W3'][0])[:,None]*np.column_stack([W['W2'],W['b2']])
def groups_rows(a):
    d=defaultdict(list)
    for i,r in enumerate(a): d[tuple(r)].append(i)
    return list(d.values())
eq=groups_rows(Q); eqraw=groups_rows(raw)
print('weighted reduced equal classes',len(eq),'size counts',Counter(map(len,eq)))
print('weighted raw equal classes',len(eqraw),'size counts',Counter(map(len,eqraw)))
print('nontrivial reduced classes',[(g,W['W3'][0,g].tolist()) for g in eq if len(g)>1])
pos=(s['D']>0).sum(1); neg=(s['D']<0).sum(1)
print('D positive counts min/percentiles',np.percentile(pos,[0,1,10,50,90,99,100]))
special=np.flatnonzero((pos<100)|(neg<100))
print('special rows',special.tolist())
for j in special:
    print('special',j,'pos neg',pos[j],neg[j],'b2',W['b2'][j], 'T',s['T'][j], 'D range',s['D'][j].min(),s['D'][j].max())
# Column cancellations among exact positive-proportional first-layer units.
colpairs=[]
for ids in s['groups'].values():
    for ai,i in enumerate(ids):
        for j in ids[ai+1:]:
            v=W['W2'][:,i]*s['scales'][i]+W['W2'][:,j]*s['scales'][j]
            colpairs.append((np.count_nonzero(v),i,j,float(np.linalg.norm(v))))
print('least nonzero column pair sums',sorted(colpairs)[:50])
print('W3 values',Counter(W['W3'][0]))
s.update(eq=eq,eqraw=eqraw,special=special,colpairs=colpairs)
with open('/work/reduced.pkl','wb') as f: pickle.dump(s,f)
