# WHY: Compute agreement of various candidates on batch 0-15.
import numpy as np

pass9 = np.load('/work/pass_9.npz')['source__outputs']
src_preds = np.argmax(pass9, axis=1)
print("Source orig preds:", src_preds)

# Candidate12 (pass10)
c12 = np.load('/work/pass_10.npz')['candidate12__outputs']
print("C12 match:", np.sum(np.argmax(c12, axis=1) == src_preds))

# Candidate14 (pass11)
c14 = np.load('/work/pass_11.npz')['candidate14__outputs']
print("C14 match:", np.sum(np.argmax(c14, axis=1) == src_preds))

# Answer (pass12)
ans = np.load('/work/pass_12.npz')['answer__outputs']
print("Ans match:", np.sum(np.argmax(ans, axis=1) == src_preds))

# Candidate6 (pass13)
c6 = np.load('/work/pass_13.npz')['candidate6__outputs']
print("C6 match:", np.sum(np.argmax(c6, axis=1) == src_preds))

# Candidate10 (pass14)
c10 = np.load('/work/pass_14.npz')['candidate10__outputs']
print("C10 match:", np.sum(np.argmax(c10, axis=1) == src_preds))
