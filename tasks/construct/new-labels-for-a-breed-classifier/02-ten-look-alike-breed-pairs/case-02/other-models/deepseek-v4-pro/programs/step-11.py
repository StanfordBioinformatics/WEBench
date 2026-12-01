# WHY: Compare sum candidate predictions on random inputs with the source's top breed's class.
import numpy as np

source = np.load('/work/pass_1.npz')
cand = np.load('/work/pass_2.npz')
source_out = source['source__outputs']  # (16, 20)
cand_out = cand['answer__outputs']  # (16, 10)

# Breed to class mapping
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c, (i, j) in enumerate(pairs):
    breed_to_class[i] = c
    breed_to_class[j] = c

source_pred = np.argmax(source_out, axis=1)  # breed
source_class = np.array([breed_to_class[b] for b in source_pred])
cand_pred = np.argmax(cand_out, axis=1)

print("Source predicted breeds:", source_pred)
print("Source classes:", source_class)
print("Candidate predictions:", cand_pred)
print("Match:", np.mean(source_class == cand_pred))
