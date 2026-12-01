# WHY: Before submitting, let's review the average+log2 rule and its justification.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

pairs = [
    (10, 11),  # Basset Hound, Beagle -> class 0
    (5, 6),    # Maine Coon, Persian -> class 1
    (14, 19),  # Keeshond, Samoyed -> class 2
    (15, 17),  # Leonberger, Newfoundland -> class 3
    (3, 4),    # Bombay, British Shorthair -> class 4
    (0, 1),    # Abyssinian, Bengal -> class 5
    (16, 18),  # Miniature Pinscher, Pug -> class 6
    (8, 9),    # American Bulldog, American Pit Bull Terrier -> class 7
    (12, 13),  # English Cocker Spaniel, English Setter -> class 8
    (2, 7),    # Birman, Ragdoll -> class 9
]
K = len(pairs)

new_w = np.zeros((K, 128))
new_b = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    new_w[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    new_b[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2)

# Save the final answer
np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Answer saved. Weights shape:", new_w.shape, "Biases shape:", new_b.shape)
print("Biases:", new_b)

# Explanation:
# Each merged class c combines two original breeds (i, j).
# Under a Gaussian generative model with shared isotropic covariance,
# the optimal linear discriminant for the merged class is the average
# of the original weight vectors, and the bias is the average of the
# original biases plus log(2) (accounting for the doubled prior).
# This corresponds to a linear approximation of the log-sum-exp of
# the two original logits, exact when the logits are equal.
# Since the two breeds in each pair are visually similar, their logits
# are often close, making this approximation accurate.
