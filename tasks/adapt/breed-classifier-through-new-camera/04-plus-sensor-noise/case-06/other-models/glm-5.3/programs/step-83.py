# WHY: Score the fresh-eval slice a: answer vs source(photo).
import numpy as np
gt = np.argmax(np.load('/work/pass_29.npz')['source__outputs'],1)
pr = np.argmax(np.load('/work/pass_30.npz')['answer__outputs'],1)
print("fresh slice a: agree", (pr==gt).sum(), "/8 | gt:", gt, "| pred:", pr)
