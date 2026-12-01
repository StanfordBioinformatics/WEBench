# WHY: analyze which hidden units contribute to misclassification by comparing fc2 weights
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

# Group 1: target 9, mis 0,5,6
target1 = 9
mis1 = [0,5,6]
# Group 2: target 3, mis 4,8,11
target2 = 3
mis2 = [4,8,11]

# For each hidden unit k, compute the weight pattern
# We want to find units where the target has high weight AND mis classes also have high weight (same sign)
# In a healthy network, the target should have high weight but mis classes should have low weight.
# So the corruption might show as mis classes having weight similar to target.
# Let's compute for each unit k: the average weight for mis classes vs target.
print("Top 10 units where target1 weight is high and mis1 average weight is also high:")
target1_w = fc2_w[target1]
mis1_avg = np.mean(fc2_w[mis1], axis=0)
# Units where both are large positive
prod1 = target1_w * mis1_avg
top = np.argsort(prod1)[::-1][:10]
for k in top:
    print(f"  unit {k}: target1={target1_w[k]:.4f}, mis1_avg={mis1_avg[k]:.4f}, prod={prod1[k]:.4f}")

print("\nTop 10 units where target2 weight is high and mis2 avg weight is also high:")
target2_w = fc2_w[target2]
mis2_avg = np.mean(fc2_w[mis2], axis=0)
prod2 = target2_w * mis2_avg
top2 = np.argsort(prod2)[::-1][:10]
for k in top2:
    print(f"  unit {k}: target2={target2_w[k]:.4f}, mis2_avg={mis2_avg[k]:.4f}, prod={prod2[k]:.4f}")

# Also check the norm of rows of fc1_w corresponding to these units? fc1_w columns? Actually fc1_w has shape (128,128): out_features, in_features. h_k = fc1_w[k] @ g + fc1_b[k]. So row k of fc1_w produces h_k. 
# So if we want to reduce the influence of unit k for mis classes, we could reduce fc2_w[mis, k] or reduce the whole unit's activation by modifying fc1_w row k.
