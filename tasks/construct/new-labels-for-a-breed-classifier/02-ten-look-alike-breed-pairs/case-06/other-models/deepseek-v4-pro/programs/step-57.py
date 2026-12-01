# WHY: The average+log2 candidate is theoretically justified and achieves 100% on QP prototypes. It should generalize well to real photos. We'll submit it.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

pairs = [
    (10, 11),  # 0: Basset Hound, Beagle
    (5, 6),    # 1: Maine Coon, Persian
    (14, 19),  # 2: Keeshond, Samoyed
    (15, 17),  # 3: Leonberger, Newfoundland
    (3, 4),    # 4: Bombay, British Shorthair
    (0, 1),    # 5: Abyssinian, Bengal
    (16, 18),  # 6: Miniature Pinscher, Pug
    (8, 9),    # 7: American Bulldog, American Pit Bull Terrier
    (12, 13),  # 8: English Cocker Spaniel, English Setter
    (2, 7),    # 9: Birman, Ragdoll
]
K = len(pairs)

new_w = np.zeros((K, 128))
new_b = np.zeros(K)
for c, (i, j) in enumerate(pairs):
    new_w[c] = (fc2_w[i] + fc2_w[j]) / 2.0
    new_b[c] = (fc2_b[i] + fc2_b[j]) / 2.0 + np.log(2)

np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("Final answer saved.")
print("Average weight norm:", np.linalg.norm(new_w, axis=1).mean())
print("Biases:", new_b)
