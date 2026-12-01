# WHY: Compute ideal merged logits from source outputs and compare various candidates on the 16 random h from pass_1.
import numpy as np
from scipy.special import logsumexp

# Load data
data1 = np.load('/work/pass_1.npz')
h = data1['source__fc1']  # (16, 128)
source_logits = data1['source__outputs']  # (16, 20)

# Ideal merged logits for the 10 classes
pairs = [(6,8), (13,15), (7,18), (2,4), (12,17), (11,19), (14,16), (3,5), (9,10), (0,1)]
n_classes = 10
n_breeds = 20
ideal_merged = np.zeros((16, n_classes))
for k, (i,j) in enumerate(pairs):
    ideal_merged[:, k] = logsumexp(source_logits[:, [i, j]], axis=1)

# Ideal hard predictions
ideal_pred = np.argmax(ideal_merged, axis=1)
print("Ideal merged predictions:", ideal_pred)

# Breed to class mapping
breed_to_class = {}
for c,(i,j) in enumerate(pairs):
    breed_to_class[i]=c
    breed_to_class[j]=c
source_breed_pred = np.argmax(source_logits, axis=1)
source_class_pred = np.array([breed_to_class[b] for b in source_breed_pred])
print("Source breed predictions:", source_breed_pred)
print("Source merged predictions (hard):", source_class_pred)

# Now compute logits for various candidates
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

# Candidate: Avg+log2
W_avg = np.array([(fc2_w[i]+fc2_w[j])/2 for i,j in pairs])
b_avg = np.array([(fc2_b[i]+fc2_b[j])/2 + np.log(2) for i,j in pairs])

# Candidate: Sum (my first)
W_sum = np.array([fc2_w[i]+fc2_w[j] for i,j in pairs])
b_sum = np.array([fc2_b[i]+fc2_b[j] for i,j in pairs])

# Candidate: LDA
lda = np.load('/work/answer_lda.npz')
W_lda = lda['new_fc2_w']
b_lda = lda['new_fc2_b']

# Candidate: LogReg
lr = np.load('/work/answer_logreg.npz')
W_lr = lr['new_fc2_w']
b_lr = lr['new_fc2_b']

# Candidate: GenAvg
gen = np.load('/work/answer_genavg.npz')
W_gen = gen['new_fc2_w']
b_gen = gen['new_fc2_b']

# Candidate: AvgLP (avg weights + LP biases)
avglp = np.load('/work/answer_avg_lp.npz')
W_avglp = avglp['new_fc2_w']
b_avglp = avglp['new_fc2_b']

# Candidate: AvgOptB (avg weights + optimized biases)
aob = np.load('/work/answer_avg_optb.npz')
W_aob = aob['new_fc2_w']
b_aob = aob['new_fc2_b']

# Candidate: OptApprox
opt = np.load('/work/answer_opt_approx.npz')
W_opt = opt['new_fc2_w']
b_opt = opt['new_fc2_b']

candidates = {
    'Avg+log2': (W_avg, b_avg),
    'Sum': (W_sum, b_sum),
    'LDA': (W_lda, b_lda),
    'LogReg': (W_lr, b_lr),
    'GenAvg': (W_gen, b_gen),
    'AvgLP': (W_avglp, b_avglp),
    'AvgOptB': (W_aob, b_aob),
    'OptApprox': (W_opt, b_opt),
}

print("\nCandidate comparison on 16 random h:")
for name, (W, B) in candidates.items():
    logits = h @ W.T + B
    # Mean squared error with ideal merged logits (up to additive constant per sample)
    # We center both to remove overall scale differences
    logits_centered = logits - np.mean(logits, axis=1, keepdims=True)
    ideal_centered = ideal_merged - np.mean(ideal_merged, axis=1, keepdims=True)
    mse = np.mean((logits_centered - ideal_centered)**2)
    # Hard prediction accuracy against ideal
    pred = np.argmax(logits, axis=1)
    acc = np.mean(pred == ideal_pred)
    # Also agreement with source hard merged
    acc_src = np.mean(pred == source_class_pred)
    print(f"  {name:10s}: MSE={mse:.6f}, ideal_acc={acc:.3f}, src_acc={acc_src:.3f}, preds={pred}")
