# WHY: Copy an already-built candidate and prepare supplied inputs for EXECUTE only.
import numpy as np, shutil, json
D=np.load('/work/source_arrays.npz')
shutil.copyfile('/work/m10_corr.npz','/work/answer.npz')
for start in range(32,512,8):
    np.save(f'/work/eval_{start:03d}.npy',D['calibration'][start:start+8])
json.dump({'source_candidate_pass_pairs':[[1,6],[10,11]],
           'candidate':'m10_corr','weights_changed_after_execution':False},
          open('/work/validation_plan.json','w'))
F=np.load('/work/answer.npz')
print('submission shapes', {k:F[k].shape for k in F.files})
print('maximum magnitude',max(np.max(np.abs(F[k])) for k in F.files))
