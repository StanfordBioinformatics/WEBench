# WHY: Summarize saved EXECUTE outputs and bound arithmetic magnitudes from weights; do not evaluate inputs or modify the edit.
import numpy as np, hashlib, json
ss=[];ee=[]
for p in range(1,26):
    r=np.load(f'/work/pass_{p}.npz')
    if p==1:
        print("Saved result keys:",r.files)
    ss.append(r['source__outputs'])
    ee.append(r['answer__outputs'])
S=np.concatenate(ss); E=np.concatenate(ee)
s=S.argmax(1); e=E.argmax(1)
T=np.zeros((10,10),dtype=int)
np.add.at(T,(s,e),1)
print("Samples:",len(s),"all output logits finite:",np.isfinite(S).all() and np.isfinite(E).all())
print("Source prediction counts:",np.bincount(s,minlength=10))
print("Prediction transitions (source row, edited column):\n",T)
print("Merged-label predictions changed to Sandal:",int(np.sum((s==7)&(e==5))),
      "of",int(np.sum(s==7)))
print("Agreement outside source-predicted merged label:",int(np.sum((s!=7)&(s==e))),
      "of",int(np.sum(s!=7)))
print("Other changed indices:",np.flatnonzero((s!=7)&(s!=e)))
print("All changed indices:",np.flatnonzero(s!=e))
# Absolute triangle bounds apply to every |x_i|<=100, not to chosen point evaluations.
z=np.load('/work/source_weights.npz'); ans=np.load('/work/answer.npz')
U=ans['U']; V=ans['V']
h1_bound=100*np.abs(z['W1']).sum(1)+np.abs(z['b1'])
aug_bound=np.r_[h1_bound,1.]
source_second_bound=np.abs(z['W2'])@h1_bound+np.abs(z['b2'])
update_bound=np.abs(U)@(np.abs(V).T@aug_bound)
h2_bound=source_second_bound+update_bound
logit_bound=np.abs(z['W3'])@h2_bound+np.abs(z['b3'])
print("Conservative maximum absolute logit bound:",float(logit_bound.max()))
print("Max factor magnitude:",max(np.abs(U).max(),np.abs(V).max()))
print("answer sha256:",hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
summary={'passes':25,'samples':200,'merged_to_sandal':int(T[7,5]),
         'source_merged_count':int(np.sum(s==7)),
         'other_agreements':int(np.sum((s!=7)&(s==e))),
         'source_other_count':int(np.sum(s!=7))}
with open('/work/measurement_summary.json','w') as f: json.dump(summary,f,indent=2)
