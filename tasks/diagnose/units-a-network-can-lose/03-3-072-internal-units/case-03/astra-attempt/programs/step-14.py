# WHY: Find global concave lower-bound certificates of positivity for the nine unresolved second-layer rows.
import numpy as np, json
from scipy.optimize import linprog
from scipy import sparse
D=np.load('/work/source_arrays.npz');T=np.load('/work/canonical.npz');K=np.load('/work/second_candidates.npz')
Z=T['Z'];N=len(Z)
results=json.load(open('/work/special_maxima.json'))
byrow={r['row']:r for r in results}
regions=np.load('/work/deletion_candidates.npz')['regions']
signslist=[np.load(f'/work/region{rid}.npz')['signs'] for rid in regions]
certs=[]
for j in np.flatnonzero(K['unresolved']):
    qn=T['Qn'][j]; neg=np.flatnonzero(qn<0);pos=np.flatnonzero(qn>0)
    patterns=[]
    if j in byrow:patterns.append(np.array(byrow[j]['region'],dtype=bool))
    patterns.extend(s[pos] for s in signslist)
    patterns.extend([np.zeros(len(pos),dtype=bool),np.ones(len(pos),dtype=bool)])
    AA=sparse.hstack([sparse.csr_matrix(Z[neg,:12]),-sparse.eye(len(neg))],format='csr')
    bb=-Z[neg,12]
    bounds=list(zip(D['lo'],D['hi']))+list(zip(np.zeros(len(neg)),T['ZU'][neg]))
    best=-np.inf;record=None
    for k,bits in enumerate(patterns):
        qa=T['Qa'][j]+(qn[pos]*bits)@Z[pos]
        res=linprog(-np.r_[qa[:12],qn[neg]],A_ub=AA,b_ub=bb,bounds=bounds,method='highs')
        val=qa[12]-res.fun if res.success else -np.inf
        if val>best:
            best=val;record=dict(row=int(j),qa=qa.tolist(),neg=neg.tolist(),qn=qn[neg].tolist(),lower_max=float(val))
        if val>1e-4:break
    print('row',j,'certified positive lower-bound maximum',best,'pattern',k)
    if best>1e-4:certs.append(record)
json.dump(certs,open('/work/positive_lowerbounds.json','w'))
