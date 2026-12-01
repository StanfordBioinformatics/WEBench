# WHY: Evaluate current answer (pass_17) on batch 0-15.
import numpy as np

pass9 = np.load('/work/pass_9.npz')['source__outputs']
src_preds = np.argmax(pass9, axis=1)
print("Source orig preds:", src_preds)

pass17 = np.load('/work/pass_17.npz')['answer__outputs']
ans_preds = np.argmax(pass17, axis=1)
print("Answer cam preds:", ans_preds)
print("Match:", np.sum(ans_preds == src_preds), "/ 16")
