# WHY: Load pass 3 (16 Gaussian random inputs) and compare LSE predictions with simple candidate.
import numpy as np

data = np.load('/work/pass_3.npz')
src_out = data['source__outputs']  # (16, 20)
h = data['source__fc1']  # (16, 128)

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

# Compute LSE logits and predictions
lse_pred = []
for k in range(16):
    lse = np.zeros(10)
    for c, (i,j) in enumerate(pairs):
        zi = src_out[k,i]; zj = src_out[k,j]
        maxz = max(zi, zj)
        lse[c] = maxz + np.log(np.exp(zi - maxz) + np.exp(zj - maxz))
    lse_pred.append(np.argmax(lse))

# Simple candidate logits and predictions
simple_w = np.zeros((10,128))
simple_b = np.zeros(10)
for c, (i,j) in enumerate(pairs):
    simple_w[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    simple_b[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2.0)
simple_logits = h @ simple_w.T + simple_b
simple_pred = np.argmax(simple_logits, axis=1)

# Also compute the source's predicted breed and map to new class
breed_to_class = {}
for c, (i,j) in enumerate(pairs):
    breed_to_class[i] = c
    breed_to_class[j] = c
src_breed_pred = np.argmax(src_out, axis=1)
src_class_pred = np.array([breed_to_class[b] for b in src_breed_pred])

print("LSE predictions:          ", lse_pred)
print("Simple candidate predictions:", simple_pred)
print("Source breed -> class predictions:", src_class_pred)
print("Match simple vs LSE:", np.mean(np.array(simple_pred) == np.array(lse_pred)))
print("Match source vs LSE:", np.mean(src_class_pred == np.array(lse_pred)))
