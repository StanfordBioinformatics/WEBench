# WHY: Find which class is predicted (max logit) for the source network on random images.
import numpy as np
src_out = np.load('/work/pass_2.npz')['source__outputs']  # 16x12
preds = np.argmax(src_out, axis=1)
print("Predictions of source network on 16 random images:")
print(preds)
# Also for the latest candidate (pass 7)
cand_out = np.load('/work/pass_7.npz')['answer__outputs']
preds_cand = np.argmax(cand_out, axis=1)
print("Predictions of candidate (pass 7) on 16 random images:")
print(preds_cand)
