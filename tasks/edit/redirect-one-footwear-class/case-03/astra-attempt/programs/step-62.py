# WHY: Consolidate saved EXECUTE measurements and verify static rank/finite bounds; no network is run and no weights are changed.
import numpy as np, json, hashlib
r=np.load('/work/reference.npz')
y=np.load('/work/selected_practice_outputs.npy')
remaining=np.load('/work/remaining_indices.npy')
for batch,p in enumerate(range(36,45)):
    ids=remaining[16*batch:16*(batch+1)]
    y[ids]=np.load(f'/work/pass_{p}.npz')['answer__outputs']
assert np.isfinite(y).all()
np.save('/work/selected_practice_outputs.npy',y)
src=r['pred'];pred=y.argmax(1);other=src!=5
summary={
    'practice_inputs':200,
    'source_label_5_count':int(np.sum(~other)),
    'source_label_5_to_7':int(np.sum((pred==7)&~other)),
    'source_label_5_retained':int(np.sum((pred==5)&~other)),
    'source_non5_count':int(other.sum()),
    'source_non5_agreement':int(np.sum((pred==src)&other)),
    'all_logits_finite':bool(np.isfinite(y).all()),
    'true_labels_available':False,
    'source_passes':list(range(1,14)),
    'answer_passes':[29,33,34,35]+list(range(36,45))
}
print(json.dumps(summary,indent=2))
print('non5 changes',[(int(i),int(src[i]),int(pred[i])) for i in np.flatnonzero(other&(src!=pred))])
a=np.load('/work/answer.npz');U=a['U'];V=a['V']
assert set(a.files)=={'U','V'}
assert U.shape==(128,4) and V.shape==(129,4)
assert U.dtype==np.float64 and V.dtype==np.float64
assert np.isfinite(U).all() and np.isfinite(V).all()
print('update rank',np.linalg.matrix_rank(U@V.T))
print('answer unchanged',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()==
      hashlib.sha256(open('/work/lowshoe_union.npz','rb').read()).hexdigest())
# Global interval upper bounds over the ENTIRE |x_i| <= 100 box, not an evaluation at a point.
d=np.load('/work/source_weights.npz')
h1_bound=100*np.abs(d['W1']).sum(1)+np.abs(d['b1'])
base_bound=np.abs(d['W2'])@h1_bound+np.abs(d['b2'])
update_bound=np.abs(U)@(np.abs(V[:-1]).T@h1_bound+np.abs(V[-1]))
h2_bound=base_bound+update_bound
logit_bound=np.abs(d['W3'])@h2_bound+np.abs(d['b3'])
print('conservative whole-domain absolute-logit bound, inflated x2:',float(2*logit_bound.max()))
with open('/work/final_measurements.json','w') as f:json.dump(summary,f,indent=2)
