# WHY: Compare predictions of source and candidate on the 8 random inputs.
import numpy as np

data = np.load('/work/pass_1.npz')
src_out = data['source__outputs']  # (8, 20)
ans_out = data['answer__outputs']  # (8, 10)

# Source predicted breeds
src_pred = np.argmax(src_out, axis=1)
print("Source predictions (breeds):", src_pred)

# Mapping from breed to new class
# class 0: 0,3; 1:6,8; 2:2,5; 3:11,17; 4:13,16; 5:15,19; 6:12,14; 7:7,18; 8:9,10; 9:1,4
breed_to_class = {}
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
for c, (i,j) in enumerate(pairs):
    breed_to_class[i] = c
    breed_to_class[j] = c
src_class_pred = np.array([breed_to_class[b] for b in src_pred])
print("Source predicted new class:", src_class_pred)

ans_pred = np.argmax(ans_out, axis=1)
print("Answer predictions:", ans_pred)

print("Match:", src_class_pred == ans_pred)

# Also check the softmax values? Let's see the top few logits for source and answer.
for idx in range(8):
    print(f"\nInput {idx}: src top breeds: {np.argsort(-src_out[idx])[:3]}, ans top classes: {np.argsort(-ans_out[idx])[:3]}")
