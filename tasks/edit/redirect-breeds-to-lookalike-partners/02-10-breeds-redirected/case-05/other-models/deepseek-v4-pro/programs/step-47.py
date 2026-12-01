# WHY: Compare predictions of source and candidate_sum on random_batch_0.
import numpy as np

data6 = np.load('/work/pass_6.npz')
source_out = data6['source__outputs']

data9 = np.load('/work/pass_9.npz')
cand_sum_out = data9['candidate_sum__outputs']

print("Source predictions:", np.argmax(source_out, axis=1))
print("Candidate_sum predictions:", np.argmax(cand_sum_out, axis=1))

redirect_map = {5:1, 12:19, 2:3, 16:14, 15:18, 10:11, 17:13, 9:8, 4:0, 7:6}
for i in range(16):
    s_pred = np.argmax(source_out[i])
    c_pred = np.argmax(cand_sum_out[i])
    req = redirect_map.get(s_pred, s_pred)
    print(f"  {i:2d}: source->{s_pred:2d} (req {req:2d}), cand->{c_pred:2d} {'OK' if c_pred==req else 'FAIL'}")
