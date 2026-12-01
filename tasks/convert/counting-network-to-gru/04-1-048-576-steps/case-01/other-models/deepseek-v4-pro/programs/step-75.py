# WHY: Check pass_7 outputs to see the error of the simple GRU candidate
import numpy as np

# Load source outputs from pass_2
p2 = np.load('/work/pass_2.npz')
source_out = p2['source__outputs']  # [16, 256, 4]

# Load candidate outputs from pass_7
p7 = np.load('/work/pass_7.npz')
cand_out = p7['answer__outputs']  # [16, 256, 4]

print("Source out shape:", source_out.shape)
print("Candidate out shape:", cand_out.shape)

# Compute max absolute error
max_err = np.max(np.abs(source_out - cand_out))
print("Max absolute error:", max_err)

# Per sequence and per output max error
for seq in range(16):
    for out in range(4):
        err = np.max(np.abs(source_out[seq, :, out] - cand_out[seq, :, out]))
        if err > 1e-4:
            print(f"Seq {seq}, out {out}: max error = {err:.6f}")

# Also compute RMS
rms = np.sqrt(np.mean((source_out - cand_out)**2))
print("RMS error:", rms)
