# WHY: Load pass_2 data (source and candidate_v1 on 8 sample inputs) and examine logits.
import numpy as np

data = np.load('/work/pass_2.npz')
source_out = data['source__outputs']  # (8,20)
cand_out = data['candidate_v1__outputs']  # (8,20)

print("Source predictions:", np.argmax(source_out, axis=1))
print("Candidate_v1 predictions:", np.argmax(cand_out, axis=1))

# Print logits for first sample
print("\nFirst sample (black) logits:")
print("Source:", source_out[0])
print("Cand_v1:", cand_out[0])

# Check the maximum logit difference
for i in range(8):
    s_pred = np.argmax(source_out[i])
    c_pred = np.argmax(cand_out[i])
    s_max = source_out[i, s_pred]
    c_max = cand_out[i, c_pred]
    print(f"Input {i}: source pred {s_pred} (max logit {s_max:.3f}), cand pred {c_pred} (max logit {c_max:.3f})")
