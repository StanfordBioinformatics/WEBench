# WHY: Analyze actual EXECUTE results for the already-built candidate; do not compute network activations or change weights.
import numpy as np
src=np.load('/work/measured.npz')
passes=[np.load(f'/work/pass_{i}.npz') for i in (25,26,27)]
L=np.concatenate([p['answer__outputs'] for p in passes])
H=np.concatenate([p['answer__hidden'] for p in passes])
p0=src['L'].argmax(1); p1=L.argmax(1)
target=np.arange(4)
eligible=target[p0[:4]==3]
print('Original-example target outputs:',np.round(L[:4],3))
print('Target predictions source -> edited:',list(zip(p0[:4].tolist(),p1[:4].tolist())))
print('Eligible target successes:',int((p1[eligible]==1).sum()),'/',len(eligible))
print('Close retention:',int((p1[4:12]==p0[4:12]).sum()),'/ 8')
print('Unrelated retention:',int((p1[12:]==p0[12:]).sum()),'/ 24')
print('Unit 100, edited target activations:',H[:4,100])
print('Non-target max absolute logit change:',np.max(np.abs(L[4:]-src['L'][4:])))
print('Other hidden units maximum change:',
      np.max(np.abs(np.delete(H-src['H'],100,axis=1))))
np.savez('/work/original_example_comparison.npz',source_predictions=p0,edited_predictions=p1,
         edited_outputs=L,edited_hidden=H)
