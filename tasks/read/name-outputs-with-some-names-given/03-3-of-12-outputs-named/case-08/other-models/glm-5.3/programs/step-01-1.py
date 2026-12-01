# WHY: Load and inspect the given weight arrays; look at the output layer (fc2 rows/biases),
# similarity structure between units, and basic statistics for any planted anchors.
import numpy as np

def A(name):
    try:
        return np.array(W[name])
    except Exception:
        return np.array(W[name])

names = ["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b","conv4_w","conv4_b",
         "conv5_w","conv5_b","conv6_w","conv6_b","attn_q","fc1_w","fc1_b","fc2_w","fc2_b",
         "names_onehot","known_units"]
for n in names:
    a = A(n)
    print(n, a.shape, a.dtype, "min %.4g max %.4g mean %.4g std %.4g" % (a.min(), a.max(), a.mean(), a.std()))

fc2_w = A("fc2_w"); fc2_b = A("fc2_b"); known = A("known_units"); noh = A("names_onehot")
print("\nknown_units:", known)
print("fc2_b:", np.array2string(fc2_b, precision=4))
print("row norms of fc2_w:", np.array2string(np.linalg.norm(fc2_w,axis=1), precision=4))

# cosine similarity between unit rows
Fn = fc2_w / (np.linalg.norm(fc2_w,axis=1,keepdims=True)+1e-12)
S = Fn @ Fn.T
print("\ncosine sim matrix (rows=units):")
print(np.array2string(S, precision=3, suppress_small=True))
