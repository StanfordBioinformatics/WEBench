# WHY: Compute classes for candidate_deblur2 on diverse noisy camera images and compare to source on original diverse images.
import numpy as np

pass8 = np.load('/work/pass_8.npz')
source_p_div = pass8['source__outputs']
cls_p = np.argmax(source_p_div, axis=1)

pass10 = np.load('/work/pass_10.npz')
cand2_y_noisy = pass10['candidate_deblur2__outputs']
cls_cand2 = np.argmax(cand2_y_noisy, axis=1)

print("Source on p (diverse):", cls_p)
print("Candidate deblur2 on y_noisy:", cls_cand2)
print("Agreement:", np.mean(cls_p == cls_cand2))
print("Number agree:", np.sum(cls_p == cls_cand2))

# Also compare logits magnitude
print("\nLogits L2 difference (first 5 images):")
for i in range(5):
    diff = np.linalg.norm(source_p_div[i] - cand2_y_noisy[i])
    print(f"  {i}: {diff:.4f}")
