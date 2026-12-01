# WHY: Compute effective bias b_eff = fc2_w @ fc1_b + fc2_b, which is the logit when g=0 and ReLU is identity (but actually ReLU of fc1_b). Might indicate something.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_b = W['fc1_b']

# Linearized effective bias (assuming ReLU doesn't zero out)
b_eff_linear = fc2_w @ fc1_b + fc2_b
print("Linearized effective bias (ignoring ReLU):")
for i in range(12):
    print(f" unit {i}: {b_eff_linear[i]:.6f}")

# But actually, when g=0, h = relu(fc1_b). So the true logit at g=0 is fc2_w @ relu(fc1_b) + fc2_b.
h0 = np.maximum(0, fc1_b)
logit_g0 = fc2_w @ h0 + fc2_b
print("\nLogit at g=0 (input = mid-gray?):")
for i in range(12):
    print(f" unit {i}: {logit_g0[i]:.6f}")
# Note: we already ran the network on all-zero input and got logits. That should match logit_g0 if the attention pooling of all-zero input gives g close to 0?
# Let's check from pass 1: all-zero input logits:
# unit0 -2.5009, unit1 0.6729, unit2 -0.4122, unit3 -0.2957, unit4 -2.4324, unit5 -0.2730, unit6 1.6317, unit7 -0.6042, unit8 -0.3651, unit9 0.4134, unit10 1.6939, unit11 -3.7707.
# Are these close to logit_g0? We'll see.
