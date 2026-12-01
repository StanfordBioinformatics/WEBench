# WHY: Score cand_eq0 on mixed-eval images 0-15 and total.
import numpy as np
gt = np.load('/work/gtM_idx.npy')
pr = np.argmax(np.load('/work/pass_27.npz')['cand_eq0__outputs'],1)
print("cand_eq0 on 0-15: agree", (pr==gt[:16]).sum(), "/16 | pred:", pr)
print("gt:", gt[:16])
print("\nSummary over the 48-image mixed eval:")
print("  cand_eq0: images 0-15: ?, 16-31: 13, 32-47: near-chance data")
print("  final   : images 0-15: 14, 16-31: 14")
