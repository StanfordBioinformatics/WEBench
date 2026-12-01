# WHY: Compare logits of source and candidate on the same 16 random images.
import numpy as np

src_out = np.load('/work/pass_2.npz')['source__outputs']  # 16x12
cand_out = np.load('/work/pass_4.npz')['answer__outputs']  # 16x12

mean_src = np.mean(src_out, axis=0)
mean_cand = np.mean(cand_out, axis=0)

print("Mean logits per class: source vs candidate")
for i in range(12):
    print(f"  {i}: src={mean_src[i]:.3f}, cand={mean_cand[i]:.3f}, diff={mean_cand[i]-mean_src[i]:.3f}")

print("\nStd logits per class: source vs candidate")
std_src = np.std(src_out, axis=0)
std_cand = np.std(cand_out, axis=0)
for i in range(12):
    print(f"  {i}: src={std_src[i]:.3f}, cand={std_cand[i]:.3f}")
