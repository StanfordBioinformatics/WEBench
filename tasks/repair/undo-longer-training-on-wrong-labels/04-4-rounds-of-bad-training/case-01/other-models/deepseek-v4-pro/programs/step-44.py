# WHY: Compute mean logits from the 8 random inputs for source network, to see bias.
import numpy as np
data = np.load('/work/pass_2.npz')
logits = data['source__outputs']
print("Logits shape:", logits.shape)
mean_logits = np.mean(logits, axis=0)
print("Mean logits per class:")
for i in range(12):
    print(f"  {i}: {mean_logits[i]:.4f}")
# Also compute the mean of unaffected classes
unaffected = [3,4,8,9]
print("Mean of unaffected:", np.mean(mean_logits[unaffected]))
# Target classes
target = [0,11]
print("Mean of targets:", np.mean(mean_logits[target]))
# Affected non-target
affected = [1,2,5,6,7,10]
print("Mean of affected:", np.mean(mean_logits[affected]))
