# WHY: Compare source and candidate predictions on the same small_pair images (4 orig, 4 cam).
import numpy as np

# Load pass data
pass6 = np.load('/work/pass_6.npz')  # source on small_pair (4 orig + 4 cam)
pass7 = np.load('/work/pass_7.npz')  # candidate4 on small_pair
pass8 = np.load('/work/pass_8.npz')  # candidate6 on small_pair

src = pass6['source__outputs']  # (8,12)
c4 = pass7['candidate4__outputs']  # (8,12)
c6 = pass8['candidate6__outputs']  # (8,12)

def get_classes(arr, name):
    print(f"\n{name}:")
    for i in range(8):
        pred = np.argmax(arr[i])
        logits = arr[i]
        print(f"  img {i}: class {pred}, max {logits[pred]:.2f}, range [{logits.min():.2f}, {logits.max():.2f}]")

get_classes(src, "Source")
get_classes(c4, "Candidate4")
get_classes(c6, "Candidate6")
# Note: first 4 are original, next 4 are camera.
# We want candidate on camera images (4-7) to predict same class as source on original images (0-3).
print("\nDesired match:")
for i in range(4):
    src_orig_class = np.argmax(src[i])
    cand_cam_class = np.argmax(c4[i+4])  # candidate4 on camera
    print(f"  pair {i}: source orig class {src_orig_class}, candidate4 cam class {cand_cam_class} {'OK' if src_orig_class == cand_cam_class else 'X'}")
    cand_cam_class6 = np.argmax(c6[i+4])
    print(f"         candidate6 cam class {cand_cam_class6} {'OK' if src_orig_class == cand_cam_class6 else 'X'}")
