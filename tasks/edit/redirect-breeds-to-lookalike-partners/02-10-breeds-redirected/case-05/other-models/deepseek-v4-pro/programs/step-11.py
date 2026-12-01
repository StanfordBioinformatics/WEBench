# WHY: Check candidate_v1 predictions vs source predictions on the 8 sample inputs.
import numpy as np

data = np.load('/work/pass_2.npz')
source_out = data['source__outputs']  # (8,20)
cand_out = data['candidate_v1__outputs']  # (8,20)

print("Source predictions:", np.argmax(source_out, axis=1))
print("Candidate predictions:", np.argmax(cand_out, axis=1))

# Also check if any source predictions were redirected breeds, and what candidate predicts for them.
redirected_sources = [5,12,2,16,15,10,17,9,4,7]
for i in range(8):
    s_pred = np.argmax(source_out[i])
    c_pred = np.argmax(cand_out[i])
    print(f"Input {i}: source->{s_pred}, candidate->{c_pred}, source in redirect? {s_pred in redirected_sources}")
