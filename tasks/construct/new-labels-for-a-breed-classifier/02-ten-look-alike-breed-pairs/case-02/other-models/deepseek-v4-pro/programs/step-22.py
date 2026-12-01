# WHY: Compute predictions of various candidates on the random inputs' h from pass_1, and compare with source's merged predictions.
import numpy as np

# Load pass data
data1 = np.load('/work/pass_1.npz')
source_fc1 = data1['source__fc1']  # (16, 128) - this is h
source_outputs = data1['source__outputs']  # (16, 20)

# Load candidates
# Sum candidate
sum_cand = np.load('/work/answer.npz')
W_sum = sum_cand['new_fc2_w']
b_sum = sum_cand['new_fc2_b']

# LDA candidate
lda_cand = np.load('/work/answer_lda.npz')
W_lda = lda_cand['new_fc2_w']
b_lda = lda_cand['new_fc2_b']

# Logistic regression candidate
logreg_cand = np.load('/work/answer_logreg.npz')
W_lr = logreg_cand['new_fc2_w']
b_lr = logreg_cand['new_fc2_b']

# LP candidate
lp_cand = np.load('/work/answer_lp.npz')
W_lp = lp_cand['new_fc2_w']
b_lp = lp_cand['new_fc2_b']

# Breed to class mapping
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c

# Source merged predictions: for each input, get the merged class of the predicted breed (hard)
source_pred_breed = np.argmax(source_outputs, axis=1)
source_pred_class = np.array([breed_to_class[b] for b in source_pred_breed])
print("Source predicted breeds:", source_pred_breed)
print("Source predicted classes:", source_pred_class)

# Function to compute logits and predictions
def predict(W, b, h):
    logits = h @ W.T + b  # (N, 10)
    return np.argmax(logits, axis=1)

pred_sum = predict(W_sum, b_sum, source_fc1)
pred_lda = predict(W_lda, b_lda, source_fc1)
pred_lr = predict(W_lr, b_lr, source_fc1)
pred_lp = predict(W_lp, b_lp, source_fc1)

print("Sum candidate predictions:", pred_sum)
print("LDA candidate predictions:", pred_lda)
print("LogReg candidate predictions:", pred_lr)
print("LP candidate predictions:", pred_lp)

# Accuracy w.r.t source merged class
print("Agreement with source:")
print("Sum:", np.mean(pred_sum == source_pred_class))
print("LDA:", np.mean(pred_lda == source_pred_class))
print("LogReg:", np.mean(pred_lr == source_pred_class))
print("LP:", np.mean(pred_lp == source_pred_class))
