# WHY: Compute the minimum-norm estimate of W2_h from W2_f = M^T W2_h.
import numpy as np

fc2_w = W['fc2_w']
M = W['mislabel_matrix']
MT_pinv = np.linalg.pinv(M.T)
print("MT_pinv:\n", MT_pinv)
W2_h_est = MT_pinv @ fc2_w  # 12x128
print("Estimated W2_h row norms:", np.linalg.norm(W2_h_est, axis=1))
# This essentially gives zero rows for classes that are not targets? Because MT_pinv has non-zero rows only for the target classes? Let's check.
# MT_pinv[i,:] is zero if i is not a target? Actually, M^T has non-zero columns only for the target classes? M has ones in columns 0 and 11 for the groups. So M^T has non-zero rows for 0 and 11? Let's see.
print("M^T:\n", M.T)
# M^T has non-zero entries in rows 0 and 11 (since columns of M with ones are 0,3,4,8,9,11). So M^T rows 0 and 11 have ones, and rows 3,4,8,9 have ones? Actually, M^T[i,j] = M[j,i]. For i=3, M[3,3]=1, so M^T[3,3]=1. So M^T has ones on diagonal for unaffected classes. So M^T is a matrix that maps the 12 classes to 12 classes, but it's not full rank.
# The pseudoinverse of M^T will have non-zero entries for the classes that are in the row space of M^T. 
# Let's just see the estimated W2_h rows. If this gives something reasonable, we could set W2_new = W2_h_est. But the first layer also changed, so we need to adjust W1 as well.

# Let's also compute an estimate for the first layer change. If we assume the healthy W1 is the faulty W1 minus some low-rank update that aligns with the mislabeling. Not sure.

# Let's step back and think about what a rank-12 edit on the first layer can do. We can add a matrix of rank 12 to [W1 | b1]. This means we can change the affine transformation by a low-rank matrix. The current W1_f is 128x128. The change ΔW1 = U1 V1^T? Actually, U1 is 128x12, V1 is 12x129, so U1 V1 is 128x129. So we can add any matrix whose row space is spanned by the 12 rows of V1, and column space by U1. This allows us to adjust the mapping for inputs g that have a component in the subspace spanned by the rows of V1 (which we can choose). So we can, for example, choose V1 to be the directions in g-space that are relevant for the affected breeds. If we can identify those directions, we can correct the first layer's behavior for those breeds while leaving the unaffected breeds unchanged (if V1 is orthogonal to the features of unaffected breeds).

# How to identify the directions in g-space that are relevant for the affected breeds? We can look at the difference in the second layer rows. The second layer rows for the target classes (0 and 11) have been modified to include the affected breeds. The directions in h-space that are important for the affected breeds might be captured by the difference between the target row and the sum of the affected rows? Not sure.

# Actually, we can use the attention query attn_q as a proxy for the important directions in g-space. But attn_q is in the f-space, not g-space. g is a weighted average of f_p. So attn_q is the direction in f-space that determines the weights. The features f_p are the output of conv6. The conv6 layer is a linear transformation. So the directions in g that are important are related to the left singular vectors of conv6.

# Let's compute the SVD of the conv6 weight matrix and see if we can find a subspace that corresponds to the affected breeds. We can look at the correlation between the conv6 filters and the second layer rows.

# I'm going to try a practical approach: I will use the EXECUTE to generate a set of logits for random inputs. Then I will fit a linear transformation T to the logits that maximizes the accuracy on a pseudo-label set created by using the mislabel matrix. How to create pseudo-labels? For each random input, I can take the source network's predicted class b, and then assign the true class as one of the breeds that map to b, chosen randomly? That would be noisy. But maybe I can use the fact that the logits themselves contain information to choose the most likely true breed among the group. For instance, for an input that the source network predicts as class 0, the true breed could be 0,5,7, or 10. I can look at the logits for classes 5,7,10: if one of them is unusually high compared to typical, maybe that's the true breed. This is like using the network's own uncertainty. I can then use these inferred labels to train a linear correction T. This is a form of self-training.

# Let's try this: 
# 1. Generate 800 random inputs.
# 2. Get source logits.
# 3. For each input, get the predicted class b = argmax L.
# 4. If b is in {0,11} (the target classes), look at the logits of the other classes in the group. For b=0, the group is {0,5,7,10}. If one of these has a logit that is significantly higher than the others (e.g., L[5] > L[0] - threshold), then assign pseudo-label 5. Otherwise, assign 0 (or random). For b=11, group {1,2,6,11}. For unaffected b, assign b.
# 5. Then, fit a linear transformation T (12x12) and bias t (12) such that T L + t approximates the one-hot pseudo-label. Since we can change W2 and b2 arbitrarily, we can set W2_new = T @ W2_f, b2_new = T @ b2_f + t. This is a rank-12 edit on the second layer (since T is 12x12, the change in W2 is (T - I) @ W2_f, which has rank at most 12). Actually, we don't even need to restrict to rank-12 on the second layer because we can set it to anything. But we also need to ensure the first layer edit is rank-12. We might not need to edit the first layer if the second layer correction is sufficient.

# Let's test this idea with a small number of queries first. We'll write code to generate random inputs, get logits, and do the pseudo-labeling. Then we'll compute a linear correction and see if it improves something? But we can't measure accuracy because we don't have true labels. However, we can check if the corrected logits have a higher "confidence" for the pseudo-labels? That's circular.

# Actually, we can use the unaffected breeds as a validation set: for inputs that the source network predicts as 3,4,8,9, we assume the prediction is correct (since the fine-tuning didn't change their labels). We can then ensure that our correction doesn't change those predictions. That gives a constraint on T: for those inputs, T should be close to identity for those classes.

# Let's design T to be the identity for the unaffected classes, and for the affected classes, we learn a mapping from the noisy logits to the true labels. Since we have no ground truth, we can use a heuristic: we want the corrected logits for class 5 to be high when the input is likely breed 5. How to know? We can use the fact that the trunk features for breed 5 are different from breed 0. The source network's logits might still have some signal: maybe L[5] is not the highest, but it might be higher for breed 5 than for breed 0. We can try to find a linear combination of the logits that separates the group.

# Without true labels, we can do a clustering of the logits for inputs that are predicted as 0, and see if there are 4 clusters. Then assign labels to clusters based on some criterion. But clustering high-dimensional data with 800 points might not work well.

# Given the time, I'll try a more direct weight-based approach. I'll assume that the healthy second layer rows for the affected breeds are orthogonal to the target row and to each other. I'll use the SVD of the faulty W2 to identify the subspace of the affected classes and then rotate the rows to be orthogonal.

# Let's look at the SVD of W2_f. The left singular vectors U (12x12) show how the classes are correlated. The first few singular vectors might capture the mislabeling structure. For instance, the first singular vector might have large components for the target classes. Let's examine U[:,0] which we printed earlier: 
# U[:,0] = [-0.07, 0.46, 0.34, 0.16, 0.09, 0.38, 0.41, 0.40, 0.09, 0.06, 0.37, -0.09]
# This vector has positive weights for many classes except 0 and 11? Actually, class 0 has -0.07, class 11 has -0.09. The other classes have positive weights, especially 1,2,5,6,7,10. So this singular vector contrasts the target classes (0,11) with the other affected classes? That might be a direction that separates the two groups.

# The second singular vector U[:,1] = [-0.26, 0.09, 0.05, 0.60, 0.45, -0.26, 0.27, -0.32, 0.10, 0.08, -0.29, 0.12]
# This has high positive for class 3 (0.60) and 4 (0.45), and negative for some others. So it might correspond to unaffected vs something.

# We can try to design a correction by zeroing out the singular vectors that correspond to the mislabeling. For instance, we can set the singular values corresponding to the noise directions to zero, and then reconstruct W2. But we need to know which singular vectors are noise.

# The mislabeling matrix M has rank 6. The noise in W2 might be confined to a 6-dimensional subspace of the 12-dim output space. The remaining 6 dimensions might be relatively clean. If we can project W2_f onto the orthogonal complement of the noise subspace, we might get a better W2.

# What is the noise subspace? It's the column space of M^T? Or the row space? Since W2_f = M^T W2_h + something, the noise might be in the column space of M^T. The column space of M^T is spanned by the columns of M^T. We can compute an orthonormal basis for that space (Q from earlier). The projection onto that space is Q Q^T. If we subtract that projection from W2_f, we might get a cleaner W2? But W2_f is 12x128; we can't project the rows. We can project the columns (each column is 12-dim). If we set W2_new = (I - Q Q^T) @ W2_f, that would project each column onto the orthogonal complement of the column space of M^T. That would zero out the component of W2 that lies in the noise subspace. Let's see what that does.

# But wait, the column space of M^T is the space of logits that are achievable by the noisy mapping. The healthy logits might lie in that space as well? Actually, the healthy logits for the affected breeds would have high values for the true classes, which are not in the column space of M^T? For breed 5, the healthy logit vector has high value at class 5. Is that vector in the column space of M^T? The column space of M^T is spanned by the columns of M^T. M^T has columns: col0 has 1s at 0,5,7,10? No, M^T[i,j] = M[j,i]. So column j of M^T is row j of M. For j=5, row 5 of M is [1,0,0,0,0,0,0,0,0,0,0,0] (since breed 5 maps to 0). So column 5 of M^T is a vector with 1 at position 0 and 0 elsewhere. That's the one-hot vector for class 0. So the column space of M^T is spanned by the one-hot vectors of the target classes (0 and 11) and the unaffected classes (3,4,8,9)? Let's list the columns of M^T:
# M^T[:,0] = M[0,:] = [1,0,0,0,0,0,0,0,0,0,0,0] (one-hot 0)
# M^T[:,1] = M[1,:] = [0,0,0,0,0,0,0,0,0,0,0,1] (one-hot 11)
# M^T[:,2] = M[2,:] = [0,0,0,0,0,0,0,0,0,0,0,1] (one-hot 11)
# M^T[:,3] = M[3,:] = [0,0,0,1,0,0,0,0,0,0,0,0] (one-hot 3)
# M^T[:,4] = M[4,:] = [0,0,0,0,1,0,0,0,0,0,0,0] (one-hot 4)
# M^T[:,5] = M[5,:] = [1,0,0,0,0,0,0,0,0,0,0,0] (one-hot 0)
# M^T[:,6] = M[6,:] = [0,0,0,0,0,0,0,0,0,0,0,1] (one-hot 11)
# M^T[:,7] = M[7,:] = [1,0,0,0,0,0,0,0,0,0,0,0] (one-hot 0)
# M^T[:,8] = M[8,:] = [0,0,0,0,0,0,0,0,1,0,0,0] (one-hot 8)
# M^T[:,9] = M[9,:] = [0,0,0,0,0,0,0,0,0,1,0,0] (one-hot 9)
# M^T[:,10] = M[10,:] = [1,0,0,0,0,0,0,0,0,0,0,0] (one-hot 0)
# M^T[:,11] = M[11,:] = [0,0,0,0,0,0,0,0,0,0,0,1] (one-hot 11)
# So the columns of M^T are just the one-hot vectors for classes 0, 11, 3, 4, 8, 9. So the column space of M^T is the subspace spanned by these 6 one-hot vectors. That means any vector in this subspace has zero entries for classes 1,2,5,6,7,10. So the projection of a logit vector onto this subspace simply zeros out the logits for those classes. That's not helpful; it would destroy the information for the affected non-target classes.

# So the column space of M^T is not the noise subspace; it's the subspace of classes that are "targets" or "unaffected". The affected non-target classes are orthogonal to this subspace. The fine-tuning likely pushed the logits towards this subspace (by increasing logits for 0 and 11, and decreasing for others). To reverse, we might want to boost the logits for the orthogonal subspace. That means we should increase the weights for classes 1,2,5,6,7,10.

# So a simple correction: we can scale up the rows of W2 for the affected non-target classes. But by how much? And we should also adjust the target rows to not be so dominant.

# Let's look at the norms: unaffected rows: ~1.0-1.2. Target rows: 0.85, 0.71. Affected non-target rows: 1.0-1.3. So they are not smaller. But the logits on the all-zero input showed class 0 is 4.37, class 5 is -1.90. So even though the row norm for class 5 is 1.21, the logit is low. That means the bias b2[5] is negative? b2[5] = -0.039. The first layer output h for all-zero input might be such that W2[5] @ h is small. So the issue is in the combination of W1 and b1.

# The fine-tuning adjusted b1 and W1 to make h such that W2[0] @ h is large and W2[5] @ h is small for inputs of breed 5. To fix, we need to adjust W1 and b1 so that for breed 5, h is aligned with W2[5].

# Since we can only make a rank-12 change to W1, we need to identify the direction in g-space that corresponds to breed 5. How? We can use the fact that the healthy W2[5] was aligned with that direction. The faulty W2[5] might still have some alignment. We can try to adjust W1 so that the projection of g onto W2[5] is increased for breed 5. But we don't have g.

# Wait, we can use the EXECUTE to run the network on some inputs and get logits. We can then use the logits to guide the edit. For instance, we can find an input that gives a high logit for class 5? But the source network gives low logit for class 5 for most inputs. We can search for an input that maximizes L_5 using black-box optimization. That input would be the network's current idea of class 5. Then we can adjust the head to make that input give even higher L_5? That might reinforce the noise.

# What if we search for an input that maximizes L_5 - L_0? That might find an input that is more like breed 5 than breed 0. If we can find such inputs for each affected breed, we can use them as prototypes to adjust the head. But black-box optimization with 800 queries might not find good prototypes, especially since the network's logits for the affected breeds are suppressed.

# Let's try a different idea: Use the mislabel matrix to compute the "inverse" mapping at the weight level. Since the fine-tuning was done with the trunk fixed, the optimal healthy head parameters satisfy a set of linear equations involving the second-order moments of g. If we assume that the fine-tuning only changed the head a little, we can approximate the healthy head by taking the faulty head and applying a transformation that makes it consistent with the correct labels.

# Consider the linear case without ReLU: L = W g + b. The healthy parameters (W_h, b_h) minimize the cross-entropy on correct labels. The faulty parameters (W_f, b_f) minimize the cross-entropy on noisy labels. The relationship between them can be derived if we know the data distribution. In particular, if the classes are Gaussian with equal covariance, the optimal W is proportional to the class means. So W_f = M^T W_h (as before). Then W_h = (M^T)^+ W_f. But as we saw, this gives zero for the affected non-target classes. That's because the linear model without ReLU doesn't have the capacity to separate the classes within a group if they are mapped to the same label. With ReLU, the network can learn a nonlinear mapping that separates them.

# The first layer with ReLU can be seen as a feature expansion that allows the second layer to separate the classes. The fine-tuning might have changed the first layer to map the affected classes to similar features, making them inseparable. To reverse, we need to change the first layer to make them separable again.

# Since we have a rank-12 edit on the first layer, we can try to add a feature that separates the classes within each group. For the group {0,5,7,10}, we need to add features that distinguish 5,7,10 from 0 and from each other. The healthy first layer had such features. We can try to recover them by looking at the faulty first layer and "unmixing" the features.

# Let's look at the SVD of fc1_w. Its singular values decay slowly. The fine-tuning might have added a low-rank update that mixes the features of the affected breeds. If we can identify the subspace of the first layer that corresponds to the mislabeling, we can project it out.

# How to identify that subspace? We can look at the gradient of the logits with respect to the first layer weights? Not available.

# Maybe we can use the second layer weights to identify the important directions in h-space for the affected classes. For the group {0,5,7,10}, the second layer rows for these classes in the healthy head were probably orthogonal to each other to allow discrimination. In the faulty head, they might be correlated. We can compute the correlation matrix of these rows and try to orthogonalize them.

# Let's look at the cosine similarities between the rows in group1: 
# row0 vs row5: -0.55
# row0 vs row7: -0.69
# row0 vs row10: -0.36
# row5 vs row7: 0.11? Actually, earlier we had row5 vs row7 cosine? Let's recompute.
