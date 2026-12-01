# WHY: Analyze EXECUTE results from passes 1-4 to understand how source and candidates behave.
import numpy as np

# Load pass data
pass1 = np.load('/work/pass_1.npz')  # source and candidate on test_images (blur only? Actually test_images had only blur, no color/gamma)
pass2 = np.load('/work/pass_2.npz')  # source on test_camera (full camera deterministic)
pass3 = np.load('/work/pass_3.npz')  # candidate on test_camera
pass4 = np.load('/work/pass_4.npz')  # candidate2 on test_camera

# Keys
print("pass1 keys:", list(pass1.keys()))
print("pass2 keys:", list(pass2.keys()))

# For pass1: source__outputs (8,12), candidate__outputs (8,12)
src1 = pass1['source__outputs']  # first 4 original, next 4 blur only
cand1 = pass1['candidate__outputs']

# pass2: source on camera
src2 = pass2['source__outputs']  # first 4 original, next 4 camera
# pass3: candidate on camera
cand3 = pass3['candidate__outputs']
# pass4: candidate2 on camera
cand4 = pass4['candidate2__outputs']

# Print per image max logit and class
def print_logits(arr, name):
    print(f"\n{name}:")
    for i in range(arr.shape[0]):
        logits = arr[i]
        pred = np.argmax(logits)
        max_val = logits[pred]
        print(f"  img {i}: class {pred}, max logit {max_val:.3f}, range [{logits.min():.3f}, {logits.max():.3f}]")

print_logits(src1, "Source on blur-only images (first 4 orig, next 4 blur)")
print_logits(cand1, "Candidate on blur-only")
print_logits(src2, "Source on camera (first 4 orig, next 4 camera)")
print_logits(cand3, "Candidate on camera")
print_logits(cand4, "Candidate2 on camera")
