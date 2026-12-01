# WHY: Check available numerical support and parameter offsets for comparing weights with standard initialization sequences.
import importlib.util, numpy as np
print("torch available:",importlib.util.find_spec("torch") is not None)
offset=0
for k in ["conv1_w","conv2_w","conv3_w","conv4_w","conv5_w","conv6_w","fc1_w","fc1_b","fc2_w","fc2_b"]:
    print(k,"offset",offset,"size",W[k].size)
    offset+=W[k].size
print("fc1 column norms",np.round(np.linalg.norm(W["fc1_w"],axis=0),2))
print("fc1 row norms",np.round(np.linalg.norm(W["fc1_w"],axis=1),2))
