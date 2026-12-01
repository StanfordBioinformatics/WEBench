# WHY: Analyze the relationship between h and fc2_w rows on random inputs.
import numpy as np
data = np.load('/work/pass_1.npz')
h = data['source__fc1']  # (16,128)
outputs = data['source__outputs']  # (16,20)
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

norms_h = np.linalg.norm(h, axis=1)
print("Norms of h:", norms_h)
print()

# For sample 0, show logits and cosines
print("Sample 0:")
h0 = h[0]
for i in range(20):
    dot = np.dot(fc2_w[i], h0) + fc2_b[i]
    cos = np.dot(fc2_w[i], h0) / (np.linalg.norm(fc2_w[i]) * np.linalg.norm(h0))
    print(f"  class {i}: logit={dot:.4f}, cos={cos:.4f}, w_norm={np.linalg.norm(fc2_w[i]):.4f}")
print("Predicted:", np.argmax(outputs[0]))
print("Logits of sample 0:", outputs[0])

# Check if h is roughly aligned with the weight vector of the predicted class.
preds = np.argmax(outputs, axis=1)
for idx in range(16):
    h_i = h[idx]
    pred = preds[idx]
    w_pred = fc2_w[pred]
    cos = np.dot(w_pred, h_i) / (np.linalg.norm(w_pred) * np.linalg.norm(h_i))
    # Also compute dot with other classes
    cos_others = []
    for j in range(20):
        if j != pred:
            cos_others.append(np.dot(fc2_w[j], h_i) / (np.linalg.norm(fc2_w[j]) * np.linalg.norm(h_i)))
    print(f"Sample {idx}: pred={pred}, cos with pred={cos:.4f}, max cos with other={np.max(cos_others):.4f}")
