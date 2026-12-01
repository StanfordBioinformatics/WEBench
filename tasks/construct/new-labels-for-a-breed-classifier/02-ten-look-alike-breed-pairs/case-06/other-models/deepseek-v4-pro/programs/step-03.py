# WHY: Analyze the original fc2 weights and biases to understand the relationships between breeds.
import numpy as np

# Load the weights from the global W
W_dict = W  # provided globally
fc2_w = np.array(W_dict['fc2_w'])  # (20, 128)
fc2_b = np.array(W_dict['fc2_b'])  # (20,)
fc1_w = np.array(W_dict['fc1_w'])  # (128, 128)
fc1_b = np.array(W_dict['fc1_b'])  # (128,)
attn_q = np.array(W_dict['attn_q'])  # (128,)

print("fc2_w shape:", fc2_w.shape)
print("fc2_b shape:", fc2_b.shape)

# Target classes: list of pairs (original breed indices)
pairs = [
    (10, 11),  # class 0: Basset Hound, Beagle
    (5, 6),    # class 1: Maine Coon, Persian
    (14, 19),  # class 2: Keeshond, Samoyed
    (15, 17),  # class 3: Leonberger, Newfoundland
    (3, 4),    # class 4: Bombay, British Shorthair
    (0, 1),    # class 5: Abyssinian, Bengal
    (16, 18),  # class 6: Miniature Pinscher, Pug
    (8, 9),    # class 7: American Bulldog, American Pit Bull Terrier
    (12, 13),  # class 8: English Cocker Spaniel, English Setter
    (2, 7),    # class 9: Birman, Ragdoll
]

# Compute the matrix of original logits when the feature h is set to the weight vector of each breed.
# We can use h_i = fc2_w[i] as a canonical feature for breed i.
# Then logit for breed j on prototype i is: fc2_w[j] @ fc2_w[i] + fc2_b[j]
# Let's compute the 20x20 matrix S.
S = fc2_w @ fc2_w.T + fc2_b.reshape(1, -1)  # S[i,j] = logit of breed j for prototype i? Actually careful:
# We want S[i,j] = logit_j for prototype i = w_j·w_i + b_j.
# So S[i,j] = w_j @ w_i + b_j.
# So S = fc2_w @ fc2_w.T + b_broadcast? Wait: fc2_w @ fc2_w.T gives (20,20) with [i,j] = w_i @ w_j (since w_i is row i). But we want w_j @ w_i = w_i @ w_j, so it's symmetric. The term should be w_j·w_i + b_j. So for each column j, we add b_j. So S = fc2_w @ fc2_w.T + fc2_b[:, np.newaxis].T? Actually we want a matrix where entry (i,j) (row i, col j) is logit for breed j on prototype i. So row i corresponds to prototype i, column j to breed j. Then entry = w_j·w_i + b_j = (fc2_w[j] @ fc2_w[i]) + fc2_b[j]. So we can compute:
# Let W = fc2_w. Then W @ W.T gives matrix with (i,j) = w_i·w_j. We need (i,j) = w_j·w_i, which is the same. So we can do:
S = fc2_w @ fc2_w.T  # (20,20) with (i,j) = w_i·w_j
# Then add b_j to each column? Actually we want for column j, add b_j to all rows. So S + fc2_b.reshape(1, -1) gives (i,j) = w_i·w_j + b_j. That's correct.
S += fc2_b.reshape(1, -1)

print("Logit matrix S (prototype i, breed j):")
print(np.array2string(S, precision=2, suppress_small=True))

# For each prototype i, the predicted breed is the argmax of S[i,:].
pred_breed = np.argmax(S, axis=1)
print("Predicted breed for each prototype:", pred_breed)

# Check if the prototype predicts itself (diagonal dominant)
diag_dominance = np.all(pred_breed == np.arange(20))
print("All prototypes predict themselves?", diag_dominance)

# Now, for each target class, we can evaluate the sum of logits for the two breeds in that class.
# Let's compute the new logit for class C on prototype i as sum of logits of the two breeds.
def class_logits_from_sum(S, pairs):
    K = len(pairs)
    L = np.zeros((20, K))
    for c, (i1, i2) in enumerate(pairs):
        L[:, c] = S[:, i1] + S[:, i2]
    return L

L_sum = class_logits_from_sum(S, pairs)
pred_class_sum = np.argmax(L_sum, axis=1)
# True class for each prototype i: find which pair contains i
true_class = np.zeros(20, dtype=int)
for c, (i1, i2) in enumerate(pairs):
    true_class[i1] = c
    true_class[i2] = c
print("True classes:", true_class)
print("Predicted by sum:", pred_class_sum)
print("Accuracy of sum on prototypes:", np.mean(pred_class_sum == true_class))

# Let's also check what happens if we use max instead of sum (nonlinear, but just for comparison)
L_max = np.zeros((20, K))
for c, (i1, i2) in enumerate(pairs):
    L_max[:, c] = np.maximum(S[:, i1], S[:, i2])
pred_class_max = np.argmax(L_max, axis=1)
print("Predicted by max:", pred_class_max)
print("Accuracy of max on prototypes:", np.mean(pred_class_max == true_class))

# Let's examine the logits for the correct class vs others for each prototype
for i in range(20):
    c = true_class[i]
    logit_correct = L_sum[i, c]
    other_logits = L_sum[i, :]
    sorted_others = np.sort(other_logits)[::-1]
    print(f"Prototype {i} (true class {c}): correct logit {logit_correct:.2f}, max other {sorted_others[1] if sorted_others[0] == logit_correct else sorted_others[0]:.2f}")

