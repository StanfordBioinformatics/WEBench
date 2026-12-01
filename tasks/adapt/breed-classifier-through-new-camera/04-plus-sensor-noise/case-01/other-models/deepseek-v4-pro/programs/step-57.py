# WHY: Load pass 8 (source on smooth original) and pass 9 (affine on smooth full) to compute agreement.
import numpy as np

pass8 = np.load('/work/pass_8.npz')
pass9 = np.load('/work/pass_9.npz')
print(pass8.files)
print(pass9.files)
src_orig_smooth = pass8['source__outputs']  # should be the key
affine_smooth = pass9['answer_affine__outputs']
print("Shapes:", src_orig_smooth.shape, affine_smooth.shape)

orig_pred = np.argmax(src_orig_smooth, axis=1)
affine_pred = np.argmax(affine_smooth, axis=1)
print("Orig preds:", orig_pred)
print("Affine preds:", affine_pred)
print("Agreement:", np.mean(orig_pred == affine_pred))
