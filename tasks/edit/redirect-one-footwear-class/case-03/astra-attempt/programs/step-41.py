# WHY: Construct learned-filter circuit edits using only spatial weight alignment, learned affine rows, and output-weight geometry.
import numpy as np, itertools, json
from scipy.optimize import nnls
d=np.load('/work/source_weights.npz');z=np.load('/work/design_basis.npz')
A,B,C=(d[k] for k in ['W1','W2','W3']);G=np.c_[B,d['b2']]
f=np.load('/work/spatial_alignment.npz')['f']
F=B@A
sim=(F@f)/(np.linalg.norm(F,axis=1)*np.linalg.norm(f))
gain=2*float(z['contrast'][z['S']].sum())
pool=np.flatnonzero((B.sum(1)<-1.5)&(np.linalg.norm(C,axis=0)<0.23))
P=np.eye(9)-np.ones((9,9))/9
t=np.zeros(9);t[7]=1;t[5]=-1
best=None
for J in itertools.combinations(pool.tolist(),4):
    co,err=nnls(P@C[:9,J],P@t)
    out=C[:9,list(J)]@co
    if np.min(co)>1e-7 and out.argmax()==7 and (best is None or err<best[0]):
        best=(err,J,co,out)
_,J,co,out=best
co*=gain/(out[7]-out[5])
def write(name,rows):
    U=np.zeros((128,4));V=np.zeros((129,4))
    for p,(j,row) in enumerate(rows.items()):
        U[j,p]=1;V[:,p]=row-G[j]
    np.savez('/work/'+name+'.npz',U=U.astype(np.float64),V=V.astype(np.float64))
    print(name,'rows',list(rows),'update norm',np.linalg.norm(U@V.T))
write('lowshoe_105',{j:co[p]*G[105] for p,j in enumerate(J)})
write('lowshoe_4',{j:co[p]*G[4] for p,j in enumerate(J)})
selected=[105,66,4]
weights=np.maximum(sim[selected],0);weights/=weights.sum()
g=sum(a*G[j] for a,j in zip(weights,selected))
write('lowshoe_consensus',{j:co[p]*g for p,j in enumerate(J)})
rows={}
for pair,det in [([88,94],105),([121,5],4)]:
    pair_gain=gain/sum(C[7,j]-C[5,j] for j in pair)
    for j in pair:rows[j]=pair_gain*G[det]
write('lowshoe_union',rows)
print('contrast gain',gain,'consensus weights',weights,'optimal carriers',J)
with open('/work/lowshoe_manifest.json','w') as fh:
    json.dump({'gain':gain,'consensus_units':selected,'consensus_weights':weights.tolist(),
               'optimal_carriers':list(J),'union_pairs':[[88,94],[121,5]]},fh,indent=2)
