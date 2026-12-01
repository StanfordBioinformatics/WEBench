# WHY: Summarize EXECUTE-only comparisons of the fixed candidates and allocate further evaluation.
import numpy as np,json
from scipy.special import softmax
state=json.load(open('/work/comparison.json'))
p1=np.load('/work/pass_1.npz')['source__outputs']
p18=np.load('/work/pass_18.npz')['source__outputs']
t=np.concatenate([p1[:8],p1[8:],p18[:8]],axis=0)
pt=softmax(t,axis=1)
rows=[]
for p,k in zip(range(19,27),state['shortlist']):
    pilot=np.load(f'/work/pass_{2+k//2}.npz')[f'c{k:02d}__outputs']
    more=np.load(f'/work/pass_{p}.npz')[f'c{k:02d}__outputs']
    y=np.concatenate([pilot,more],axis=0)
    tv=np.abs(softmax(y,axis=1)-pt).sum(1)/2
    r=dict(id=k,tv=float(tv.mean()),tv_se=float(tv.std(ddof=1)/np.sqrt(len(tv))),
           agreement=float(np.mean(y.argmax(1)==t.argmax(1))))
    rows.append(r)
rows.sort(key=lambda r:r['tv'])
print("24-example comparison:")
for r in rows: print(r)
finalists=[r['id'] for r in rows[:2]]
state['stage2']=rows
state['finalists']=finalists
# Exactly 128 fresh indices, excluding all 24 examples already used.
used=set([5,29,54,78,103,127,152,176]+[0,1,2,3,4,6,7,8,9,10,11,12,13,14,15,16])
new=[i for i in range(200) if i not in used][:128]
state['final_indices']=new
state['batches']=[new[i:i+16] for i in range(0,128,16)]
json.dump(state,open('/work/comparison.json','w'),indent=2)
print("Finalists:",finalists)
print("Batches:")
for j,b in enumerate(state['batches']): print(j,b)
