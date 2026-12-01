# WHY: Score fresh slices a and b (answer on camera images vs source on photos).
import numpy as np
gt_a = np.argmax(np.load('/work/pass_29.npz')['source__outputs'],1)
pr_a = np.argmax(np.load('/work/pass_30.npz')['answer__outputs'],1)
gt_b = np.argmax(np.load('/work/pass_32.npz')['source__outputs'],1)
pr_b = np.argmax(np.load('/work/pass_31.npz')['answer__outputs'],1)
print("fresh slice a:", (pr_a==gt_a).sum(), "/8")
print("fresh slice b:", (pr_b==gt_b).sum(), "/8")
print("fresh total:", (pr_a==gt_a).sum()+(pr_b==gt_b).sum(), "/16")
