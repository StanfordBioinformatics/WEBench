# WHY: Compare predictions of source and candidate A on the first batch of 16 random inputs.
import numpy as np

data6 = np.load('/work/pass_6.npz')
source_out = data6['source__outputs']  # (16,20)

data7 = np.load('/work/pass_7.npz')
candA_out = data7['candidate_A__outputs']  # (16,20)

print("Source predictions:", np.argmax(source_out, axis=1))
print("Candidate A predictions:", np.argmax(candA_out, axis=1))

# Check if any source prediction is a redirected breed, and whether candidate predicts the required target.
redirect_map = {5:1, 12:19, 2:3, 16:14, 15:18, 10:11, 17:13, 9:8, 4:0, 7:6}
for i in range(16):
    s_pred = np.argmax(source_out[i])
    c_pred = np.argmax(candA_out[i])
    req = redirect_map.get(s_pred, s_pred)
    print(f"  {i:2d}: source->{s_pred:2d} (req {req:2d}), cand->{c_pred:2d} {'OK' if c_pred==req else 'FAIL'}")
