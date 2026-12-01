# WHY: Summarize saved outputs and prepare inputs for comparing existing candidates; no network evaluation or fitting occurs.
import numpy as np
z=np.load('/work/source_arrays.npz');idx=np.load('/work/eval_indices.npy')
src=[];out=[]
for i in range(1,20):
    p=np.load(f'/work/pass_{i}.npz')
    src.append(p['source__outputs'])
    out.append(p['candidate_r12__outputs'] if i<=11 else p['answer__outputs'])
src=np.vstack(src);out=np.vstack(out)
sq=np.mean((out-src)**2,axis=1)
bad=np.where(src.argmax(1)!=out.argmax(1))[0]
print('Rank 12: n',len(src),'relative RMS',np.sqrt(sq.mean())/2.722005621256529,
      'mismatches',bad.tolist(),'max relative error',np.sqrt(sq.max())/2.722005621256529)
for k in range(4):
    np.save(f'/work/aux16_{k}.npy',z['calibration'][idx[32+16*k:48+16*k]])
np.savez('/work/validation_first96.npz',source=src,rank12=out)
