# WHY: Compare candidate state vs source state for a short sequence to understand errors
import numpy as np

# Load source state from pass_1 (the 10 short sequences)
p1 = np.load('/work/pass_1.npz')
source_state = p1['source__state']  # [10, 10, 48]

# Load candidate state from pass_7? Wait, pass_7 used inputs_256.npy. We need candidate state for pass_1 inputs.
# Let's run candidate on pass_1 inputs. The inputs for pass_1 were inline. We can save them and run.
# Actually, we can just look at pass_7 for the first sequence and compare.
p7 = np.load('/work/pass_7.npz')
cand_state = p7['answer__state']  # [16, 256, 48]
source_state_p2 = np.load('/work/pass_2.npz')['source__state']  # [16, 256, 48]

# Compare unit 1 over first 20 steps of first sequence
print("Unit 1: source vs candidate")
for t in range(20):
    print(f" t={t}: src={source_state_p2[0,t,1]:.6f}, cand={cand_state[0,t,1]:.6f}")

# Also unit 32
print("\nUnit 32:")
for t in range(20):
    print(f" t={t}: src={source_state_p2[0,t,32]:.6f}, cand={cand_state[0,t,32]:.6f}")

# Unit 21 (constant 4)
print("\nUnit 21:")
for t in range(20):
    print(f" t={t}: src={source_state_p2[0,t,21]:.6f}, cand={cand_state[0,t,21]:.6f}")
