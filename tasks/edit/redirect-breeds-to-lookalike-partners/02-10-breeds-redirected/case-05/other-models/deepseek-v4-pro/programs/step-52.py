# WHY: Load source and candidate_v1 outputs for batch 0, compute predictions, and analyze agreement.
import numpy as np

data6 = np.load('/work/pass_6.npz')
source_out = data6['source__outputs']  # (16,20)
data8 = np.load('/work/pass_8.npz')
cand_v1_out = data8['candidate_v1__outputs']  # (16,20)

source_pred = np.argmax(source_out, axis=1)
cand_pred = np.argmax(cand_v1_out, axis=1)
print("Source predictions:", source_pred)
print("Candidate_v1 predictions:", cand_pred)

# Redirect mapping
redirect_map = {5:1, 12:19, 2:3, 16:14, 15:18, 10:11, 17:13, 9:8, 4:0, 7:6}
# For each input, check if candidate predicts the required target when source predicts a redirected breed.
print("\nAgreement:")
for i in range(16):
    s = source_pred[i]
    c = cand_pred[i]
    if s in redirect_map:
        req = redirect_map[s]
        status = "OK" if c == req else f"FAIL (got {c})"
        print(f"  {i}: source {s} -> req {req}, cand {c} {status}")
    else:
        # source predicts a target breed; candidate should predict the same (preservation)
        status = "OK" if c == s else f"FAIL (got {c})"
        print(f"  {i}: source {s} (target), cand {c} {status}")
