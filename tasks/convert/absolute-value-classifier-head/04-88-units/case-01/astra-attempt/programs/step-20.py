# WHY: Copy an already-built, compared candidate unchanged to the submission path; no fitting or new network evaluation occurs.
import shutil, numpy as np
shutil.copyfile('/work/candidate_r12.npz','/work/answer.npz')
a=np.load('/work/answer.npz')
print([(k,a[k].shape,str(a[k].dtype),float(np.max(np.abs(a[k])))) for k in a.files])
print('Design: 76 merged nonlinear terms plus 12 box-positive absolute-value units encoding the full affine term.')
