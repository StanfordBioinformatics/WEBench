# WHY: Examine the first layer bias change due to fine-tuning. Maybe we can revert it by subtracting the mean of the biases for the affected classes.
import numpy as np

fc1_b = W['fc1_b']
fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

# The first layer bias is a 128-dim vector. The fine-tuning might have added a direction that helps the target classes.
# We can try to identify that direction by looking at the gradient of the logits with respect to b1.
# The logit L_j = W2[j] @ relu(W1 g + b1) + b2_j.
# The gradient of L_j w.r.t. b1 is W2[j]^T * diag(relu'(W1 g + b1)) * something? Actually, d L_j / d b1 = W1^T @ (W2[j] * relu')? No.

# Let's look at the difference between the faulty b1 and what it would be if we set it to the mean of the unaffected? Not helpful.

# Another idea: Use the SVD of the difference between the faulty W1 and a low-rank approximation of it. The fine-tuning update might be captured in the last few singular vectors.
# Let's compute the SVD of W1_f and see if the last singular vectors correspond to the mislabeling.
U, s, Vt = np.linalg.svd(fc1_w, full_matrices=False)
# The singular vectors with small singular values might be noise, but the fine-tuning might have added structure in the middle.
# Let's project W1_f onto the top k singular vectors and see the residual.
k = 116  # rank 12 less
W1_low = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
W1_res = fc1_w - W1_low
print("W1_res norm:", np.linalg.norm(W1_res))
# The residual might contain the fine-tuning change. But we don't know which part of it is healthy.

# Actually, we can try to remove the component of W1 that aligns with the mislabel directions in the output space. 
# The mislabel directions in the output space are the column space of M^T. The rows of W1 that are most affected might be those that contribute to the target classes.
# Let's compute the "importance" of each row of W1 for each class by looking at W2 @ W1.
A = fc2_w @ fc1_w  # 12x128
# For each row i of W1 (size 128), its contribution to class j is A[j,i] (since W2[j] @ W1 = A[j,:]).
# The fine-tuning might have increased A[0,i] for i corresponding to features of breeds 5,7,10, and decreased A[5,i] etc.
# We can't change A directly with low rank, but we can change W1.

# Let's try a different approach: Use the EXECUTE to run the source network on a large set of random inputs, and then use the logits to learn a linear correction on the logits. Since we have 48 passes left (each up to 16 samples), we can run up to 768 random inputs. We can then treat the source logits as noisy labels, and use the mislabel matrix to create "corrected" labels. But we don't have the true labels. However, we can use the following: For each input, we can compute the logits L. Then we can define the "corrected" logits L_c by applying the pseudoinverse: L_c = MT_pinv @ L. This gives a 12-dim vector. We can then take the softmax of L_c and use the argmax as the pseudo-true label. But that's circular.

# Instead, we can use the unaffected breeds: for any input that the source network classifies as an unaffected breed, we can trust that prediction. For inputs classified as affected, we don't know. But we can use the mislabel matrix to know that if it's classified as 0, the true breed is one of {0,5,7,10}. We can then try to learn a linear transformation T that maps L to a vector where the max is the true breed, but we don't know which one. This is a weakly supervised problem.

# Maybe we can use the fact that the network was trained with dropout, and the faulty head might have higher variance in its logits for the affected breeds. Not measurable.

# Let's try a more systematic optimization: We want to find U1, V1, U2, V2 such that the repaired network's logits L_rep are close to what the healthy network would produce, but we can only evaluate on the hidden test set, which we don't have. However, we can use the given trunk to compute g for any input we can generate, but we can't run the trunk outside EXECUTE. We can use EXECUTE to get logits, but we can't get g. However, we can run the source network and our candidate on the same inputs and compare logits. If we had the healthy logits for those inputs, we could minimize the difference. We don't have healthy logits.

# But we can use the fact that the fine-tuning was done on the training photographs. The training photographs are not available, but we can generate inputs that are likely to be similar to them? No.

# Wait, we can use the EXECUTE to run the source network on the training photographs? No photographs.

# Let's read the task again: "Hidden test photographs" are used for grading. "Training photographs" were used for training. "The trunk was not changed by the fine-tune." So the trunk is exactly the same as the healthy network's. The only difference is the head. The healthy head is not given. The faulty head is given. The fine-tuning was done on the training photographs with relabeled labels. So the faulty head was trained to minimize the cross-entropy on the relabeled training data. The healthy head was trained on the correct training data. Both heads see the same g vectors (since trunk is fixed). So the difference between the two heads is entirely due to the difference in labels.

# If we could get the g vectors for the training photographs, we could train a new head from scratch on the correct labels. We don't have the photographs, but we have the trunk. Can we generate the g vectors by running the trunk on random photographs? Not without the photographs. But maybe we can use the fact that the training photographs are natural images of the breeds. We could use a generative model to create synthetic images? Not allowed (no outside data).

# However, we can use the network itself to generate images! We can perform gradient ascent on the input to maximize a logit. Since we can run the network via EXECUTE, we can do black-box optimization to find an input that maximizes L_i for each i. These inputs would be the network's "prototypes" for each class. Since the network was fine-tuned, the prototype for class 0 will be a blend of breeds 0,5,7,10. But we can then use these prototypes to adjust the head: we want the prototype for class 0 to actually be recognized as breed 0? No, we don't know which breed it is.

# But we can do the following: Find prototypes for the unaffected classes (3,4,8,9) by maximizing L_3, etc. These should be good prototypes for those breeds. Then, for the affected classes, we can find prototypes by maximizing the logit for the target classes (0 and 11) and then use some method to split them? For example, we can find many inputs that give high L_0, and then cluster them into 4 groups based on their logit vectors. The clusters might correspond to breeds 0,5,7,10. Then we can assign labels to the clusters based on some prior (e.g., the cluster with the highest L_5 might be breed 5). This is like unsupervised clustering. With enough queries (say 200), we might get reasonable clusters. Then we can train a new head (using rank-12 edits) to classify those prototypes correctly. This is a plausible approach.

# But we have only 50 passes total. Each pass can use up to 16 samples. We've used 4 passes. So 46 passes left * 16 = 736 samples max. We can run the source network on up to 736 random inputs. We can also run candidate networks. If we use 700 random inputs, we can get their logits. Then we can do clustering and train a correction. However, training a correction would require running candidate networks on those inputs to evaluate loss? We can do the training in Python using the logits as features. Since we can change W2 arbitrarily, we can just solve a linear system on the logits directly: we want to find a matrix T (12x12) and bias t (12) such that for each input, T L + t is a one-hot vector for the true class. If we had labels, we could do least squares. We can generate pseudo-labels via clustering.

# Let's try this: Use 300 random inputs (19 passes of 16). Get their source logits. Then, for each input, we have a 12-dim logit vector. We'll cluster these vectors into 12 clusters using k-means. Then we assign each cluster a breed label based on the unaffected classes: for clusters that have high average logit for class 3, we label as 3, etc. For the remaining clusters, we assign the affected breed labels. Then we train a linear classifier (T, t) on the logits to predict the cluster labels. Then we set W2_new = T @ W2_f, b2_new = T @ b2_f + t. This is a rank-12 edit on W2 (since T is 12x12). We also might need to adjust W1, but maybe the linear correction on logits is enough.

# Let's test this with a small number of inputs first. We'll generate 48 inputs (3 passes), get logits, cluster, and see if clusters are separable.

# Actually, we can do this without EXECUTE for the training part: we can generate random g vectors? No, we can't generate g. We can only generate images and run them through EXECUTE to get logits. So we need to use EXECUTE to get the logits for our synthetic images. The synthetic images we generate (uniform noise) may not be similar to natural images, so the logits may not be meaningful. The network was trained on natural images; its behavior on noise is arbitrary. So clustering on noise logits might not give the right clusters. We need to generate images that lie on the natural image manifold. We can try to use the network to generate more natural images by doing gradient ascent on the logits. But we can't compute gradients. We can do black-box optimization: random search, evolutionary strategies, etc. That would take many queries per prototype.

# With 700 queries, we can try CMA-ES or a simple random search to find inputs that maximize L_i. For each class i, we can run a few iterations of random perturbation to increase L_i. We might get images that are somewhat natural. Then we can use those as prototypes. But 700 queries might be too few for 12 classes.

# Let's consider a simpler weight-based heuristic that might work. We observed that the faulty W2 rows for the affected classes have high negative correlations with the target row. The healthy rows likely had positive correlations with the target row? No, the healthy rows for different classes should be approximately orthogonal to allow discrimination. So the fact that they are negatively correlated with the target row might indicate that the fine-tuning pushed them in the opposite direction. If we flip the sign of the affected rows and then orthogonalize, we might recover the healthy rows. Let's try that: For group1, set v5 = -W2_f[5], v7 = -W2_f[7], v10 = -W2_f[10], v0 = W2_f[0] - (v5+v7+v10)? No, if W2_f[0] = healthy0 + healthy5 + healthy7 + healthy10, and W2_f[5] = -healthy5, then healthy5 = -W2_f[5]. Then healthy0 = W2_f[0] - (-W2_f[5]) - (-W2_f[7]) - (-W2_f[10]) = W2_f[0] + W2_f[5] + W2_f[7] + W2_f[10]. That's exactly what we did in the "flip" candidate. Let's check the logits of that candidate on the random inputs: they were huge negative for class 0 and huge positive for the affected? Actually, we saw logits: class 0 was -15, class 1 was +21, etc. That's because we flipped signs and summed, resulting in large norms. We need to scale them down.

# In the "flip" candidate, we set W2_new[0] = W2_f[0] + W2_f[5] + W2_f[7] + W2_f[10]. The norm became 3.2, which is large. We need to scale it down to match the average unaffected norm (~1.06). So we should scale the whole group by a factor. Let's try scaling each row to have norm equal to the mean unaffected norm. We did something similar with SVD but with signs flipped? In the SVD approach, we orthogonalized but didn't flip signs; we kept the sign that gave positive dot product with the original row. That might have kept the negative correlation? Actually, in the SVD approach, we set the new row to be the right singular vector (with sign such that dot with original is positive). If the original row is negatively correlated with the healthy direction, then flipping sign might be correct. We can try flipping the sign of the affected rows before SVD, or simply flip the affected rows and then orthogonalize.

# Let's test a variant: For group1, assume healthy5 = -W2_f[5], healthy7 = -W2_f[7], healthy10 = -W2_f[10], healthy0 = W2_f[0] + W2_f[5] + W2_f[7] + W2_f[10]. Then scale each to have norm = target_norm_mean. For group2, similarly. Then we orthogonalize them to remove any remaining correlation. Let's implement that.

# Actually, if we assume the fine-tuning exactly flipped the affected rows, then the sum for the target row recovers the healthy target row. But are the affected rows exactly flipped? Their norms are similar to unaffected, so they might be the healthy rows but with sign reversed? But healthy rows should have positive correlations with their own features. If they are flipped, they would give low logits for their own breed. That matches the fine-tuning objective (make L_5 low for breed 5). So yes, the affected rows might have been negated. But wait, the fine-tuning also updated W1 and b1, so the features h might have been altered such that the negated W2[5] still gives high logit for something else? No, the loss pushes L_5 to be low for breed 5, which can be achieved by negating W2[5] (so that its dot product with h becomes negative). But then for other breeds, L_5 might become negative as well. That's fine for the noisy loss. So it's plausible that W2_f[5] ≈ -healthy5.

# Let's check the logits of the source network on random inputs: L_5 is always negative and large in magnitude? In our 8 random inputs, L_5 was around -5 to -6, while L_0 was around 8. So L_5 is indeed very negative. That supports the idea that W2_f[5] is roughly -healthy5 (since healthy5 would give positive logits for breed 5, but the network now gives negative for all inputs). So flipping the sign of W2_f[5] might recover healthy5.

# Let's test this by creating a candidate where we flip the signs of the affected non-target rows and adjust the target rows accordingly, then scale norms.

