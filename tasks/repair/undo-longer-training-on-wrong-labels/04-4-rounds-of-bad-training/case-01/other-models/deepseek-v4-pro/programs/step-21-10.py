# WHY: Look at the mislabel matrix and think about how to invert its effect on the second layer.
# Since the second layer can be completely replaced, we can set W2_new to be any matrix.
# What if we set W2_new to be the healthy W2 that we can estimate by assuming that the first layer is unchanged?
# Let's assume that the first layer W1_f and b1_f are close to healthy. Then the healthy W2 would be such that 
# W2_h h + b2_h gives correct logits. The faulty W2_f gives noisy logits.
# The difference in logits for a sample of breed a is roughly: L_f - L_h = (W2_f - W2_h) h + (b2_f - b2_h).
# The fine-tuning tried to make L_f[0] high for breeds 5,7,10. So (W2_f[0] - W2_h[0]) . h > 0 for those breeds.
# If we can find the direction in h-space that characterizes breeds 5,7,10, we can adjust the rows.
# That direction might be the mean of h for those breeds. But we don't have it.

# However, we can use the fact that the fine-tuning was done on a set of g vectors. The first layer W1 and b1 were also updated.
# The update to W1 and b1 might have been to make h such that the second layer can separate the noisy classes.
# Maybe we can reverse-engineer the update by looking at the gradient of the loss at the faulty head.
# Since we can't compute the gradient without data, we might use a synthetic dataset.
# We can generate random g vectors from a standard normal distribution, pass them through the head, and compute the loss with noisy labels? But what noisy labels? We don't know the true breed for random g.

# Alternatively, we can use the fact that the healthy head was trained on the correct labels. The correct labels for the training data are not available, but we can assume that the training data for each breed was balanced. The mislabel matrix tells us which breeds were mapped to which label. 
# If we had the g vectors for the training data, we could cluster them into 12 groups. Not available.

# Let's try a completely different approach: Use the EXECUTE to run the source network on 800 random inputs, then train a linear classifier on the logits to predict something? No labels.

# Maybe we can use the EXECUTE to find inputs that maximize the difference between classes. For example, find an input that maximizes L_0 - L_5. That might be a prototype for class 0 vs 5. But we need to know which is which.

# Wait, we can use the fact that the unaffected breeds are known. We can find inputs that maximize L_3, L_4, L_8, L_9. Those are likely good examples of those breeds. Then we can use those inputs to adjust the head? Not sure.

# Let's step back and think about the name "repair-trajectory-l4". "trajectory" might mean that the fine-tuning trajectory is given? No, only the final state is given. "l4" might mean "layer 4"? No, there are conv layers.

# Maybe the intended solution is to compute the weight update that would occur if we did one step of gradient descent on the correct labels, and then apply the inverse of that? That is, use the mislabel matrix to compute the gradient of the correct loss at the faulty head, and take a step in that direction. But we need the training data for the gradient.

# However, we can approximate the gradient of the loss on the training data by using the fact that the training data is the same as the fine-tuning data but with correct labels. The fine-tuning data is 6,212 g vectors. We don't have them, but we can generate them by running the trunk on the training photographs? No photos.

# Is there any way to recover the g vectors from the head weights? The head is a two-layer network. The fine-tuning was done with the head only. The g vectors are the inputs. The head parameters were updated by gradient descent. If we have the initial head (healthy) and the final head (faulty), we could integrate the gradient to find the g vectors? Not without the trajectory.

# But we have only the final head. The initial head is unknown.

# Let's think about the possibility that the healthy head is the one that minimizes the cross-entropy on the correct labels. If we could write down the optimality conditions for the healthy head in terms of the data moments, we might be able to solve for the data moments using the faulty head and the mislabel matrix. For a two-layer network with ReLU, the optimal parameters satisfy certain equations involving the expected values of h and its outer products. If we assume the healthy head was trained to convergence, the gradient of the loss with respect to W2 is zero: E[(softmax(L_h) - e_a) * h^T] = 0 for each class a. This gives 12*128 equations. Similarly for W1 and b1. These involve the data distribution. The faulty head was trained further, so its gradients with respect to the noisy loss are small. So we have another set of equations. By combining them, we might solve for the data moments. That seems highly complex and underdetermined.

# Maybe there's a simpler property: The fine-tuning was done with dropout 0.3 on g and on h. Dropout means that during training, the network saw noisy versions of g and h. At test time, the full g and h are used. The weights are trained with dropout, so they are scaled to compensate. The given weights are the ones after fine-tuning, so they already incorporate the dropout scaling? In PyTorch, dropout is applied during training, and at test time it's turned off. So the weights are trained with the dropout noise, but the final weights are used as-is. There's no scaling after training. So the weights are fine.

# Let's look at the actual values of the weights to see if there's a pattern that suggests a low-rank update. We can compute the difference between the faulty W2 and what it would be if we set the affected rows to something else.

# What if we set the rows for the affected breeds (1,2,5,6,7,10) to be the same as the row for the target breed (0 or 11) but with a negative sign? That doesn't make sense.

# Let's try to use the following intuition: The healthy head's second layer rows for the affected breeds were likely orthogonal to each other and to the target breeds, to allow discrimination. The fine-tuning made the rows for the target breeds a sum of the affected rows, and made the affected rows smaller. If we can find the subspace spanned by the affected rows in the healthy head, we can try to reconstruct them.

# We can look at the SVD of the faulty W2. The left singular vectors show how the output classes are correlated. We can see which classes have similar profiles. For instance, if rows 0,5,7,10 are similar in the faulty head, they would have high cosine similarity. But we saw row 0 has negative correlation with 5,7,10. So they are not similar; they are opposite. That might be because the network learned to make class 0 high and class 5 low for breed 5. So row 0 and row 5 are anti-correlated.

# To repair, we might want to make row 5 more aligned with the features of breed 5. But what are those features? They might be represented in the first layer weights.

# Let's examine the first layer weights. fc1_w is 128x128. Its rows might correspond to features. The second layer combines them. If we can find which rows of fc1_w are important for each class, we can adjust them.

# We can compute the matrix product A = W2 @ W1. Each row of A is a 128-dim vector that directly maps g to a logit (ignoring ReLU and bias). The healthy A should have the property that for breed a, the a-th component of A g is high. So the rows of A should be aligned with the class means of g. The faulty A has rows that are mixtures.

# If we can estimate the class means of g from the trunk, we could set the rows of A to be those means. How to estimate the class means of g from the trunk? The trunk is a deep network. We can't run it. But we can use the fact that the trunk was trained with the healthy head. The healthy head's A was such that A * mean_g_a is high for class a and low for others. That doesn't give us the means.

# Another idea: The attention pooling computes g = sum_p softmax(attn_q . f_p) f_p. If we ignore the softmax, g is approximately the feature at the position with the highest attention. That position is likely the most discriminative part of the image. The attention query attn_q is learned. It might be that attn_q is the direction that maximizes the separation between classes. In fact, attn_q could be the first left singular vector of the linear classifier? Not sure.

# Let's compute the covariance of f? We don't have f.

# Given the time constraints, maybe we should attempt a heuristic repair: Use the mislabel matrix to define a correction to the second layer biases and weights that boosts the affected classes and suppresses the target classes for inputs that are likely from the affected breeds. But how to identify such inputs? We can use the fact that the first layer's output h might still contain information about the true breed. We can try to find a linear classifier on h that separates the affected breeds from the target breeds, and then use that to adjust the logits.

# Since we can change W2 arbitrarily, we can set W2_new to be a linear classifier that is trained on some pseudo-data. We can generate pseudo-data by running the source network on random inputs and using the logits to assign pseudo-labels? No labels.

# Wait, we can use the source network's predictions on random inputs as noisy labels, and then use the mislabel matrix to "correct" those labels? For a random input, the source network predicts some class b. The true class could be any a such that M[a,b]=1. So we can generate a pseudo-dataset where each input has a set of possible true classes. Then we can train a new head to predict any of those possible classes? That would be a multi-label problem. But we can't train because we can't run the trunk to get g for those inputs (we only get logits, not g). And we can't train the first layer without g.

# However, we can train the second layer alone if we have h. But we don't have h.

# But we can get h by running the network with a modified first layer? No, EXECUTE only returns logits.

# What if we use the fact that we can submit candidate networks and run them? We can submit a candidate that is the source network with the first layer unchanged and the second layer replaced by some initial guess. Then we can run it on inputs and get logits. We can then compare with the source logits. But we still don't have labels.

# Maybe we can use the EXECUTE to find the direction in the input space that corresponds to each class by doing something like: generate random inputs, get logits, and then use the logits to guide a search? But 800 queries is small for 12 classes.

# Let's consider a different perspective: The task says "repair with a rank-12 edit". The rank-12 edit on the last two layers is exactly the capacity needed to "undo" a rank-12 change. Perhaps the fine-tuning change Δθ is exactly rank-12. If we can find a basis for that change, we can subtract it. How to find that basis? We can look at the difference between the faulty head and a "neutral" head. What is a neutral head? A head that outputs equal logits for all classes? Or a head that outputs the prior distribution?

# The healthy head was trained on a balanced dataset (130 per breed). So the prior is uniform. The faulty head was fine-tuned on an imbalanced dataset (since multiple breeds map to the same label, the effective number of samples for class 0 is 4*130 = 520, while for class 3 it's 130). So the logits for class 0 might be generally higher due to the imbalance. We can correct the logit biases to be equal? But the all-zero input gave high logit for class 0 even before fine-tuning? We don't know the healthy logits for all-zero.

# Let's check the all-zero logits from the source: class 0 is 4.37, class 11 is 0.47, others negative. If the healthy head also had class 0 highest for all-zero, that might be normal. But the fine-tuning might have exaggerated it.

# We can try to estimate the healthy logits for all-zero by assuming that the fine-tuning only affected the head and the all-zero input is a "neutral" input. The change in logits for all-zero is due to changes in W2, b2, and the fact that h for all-zero might be zero? If g for all-zero is zero? Not necessarily, because the trunk has ReLUs and biases, so g is not zero. But we can't compute g.

# Let's try to compute the logits of the source network on many random inputs and see the distribution of predictions. We can then apply a linear correction to make the predictions more uniform? Not sure.

# I think I need to try a more systematic approach. Let's formulate the problem mathematically.

# Let the healthy head be H_h(g) = W2_h relu(W1_h g + b1_h) + b2_h.
# The faulty head is H_f(g) = W2_f relu(W1_f g + b1_f) + b2_f.
# The fine-tuning was done on a dataset D = {(g_i, y_i)} where y_i is the mislabel.
# The initial head was H_h. The fine-tuning did SGD on the cross-entropy loss L(H(g), y).
# After 392 steps, we have H_f.

# We want to find a head H_r such that H_r ≈ H_h.
# We are allowed to set H_r(g) = (W2_f + U2 V2) relu((W1_f + U1 V1) g + (b1_f + U1 V1[:, -1])) + (b2_f + U2 V2[:, -1]).
# Actually, the edit is on the augmented matrix [W1 | b1] and [W2 | b2]. So U1 V1 is a 128x129 matrix added to [W1 | b1]. So the new bias b1_new = b1_f + (U1 V1)[:, -1]. Similarly for b2.

# The rank of U1 V1 is at most 12. So the change to the first layer is limited.

# If we assume that the fine-tuning change is approximately low-rank, we can try to find U1, V1, U2, V2 that minimize some objective. What objective? We want the new head to have high accuracy on the hidden test photographs. Since we can't measure that, we need a proxy objective that can be computed from the weights and the mislabel matrix.

# One proxy: The new head should classify the training data correctly. The training data is not available, but we can use the fact that the training data for the fine-tuning is the same g vectors. If we could generate the correct labels for those g vectors, we could try to make the new head fit them. The correct labels are the true breeds. We can infer the true breed for each g vector from the fact that the fine-tuning used mislabels. But we don't have the g vectors.

# However, we can use the fact that the fine-tuning was done with a fixed set of g vectors. The final head H_f is the result of training on those g vectors with mislabels. If we assume that the training converged to a point where the average gradient is small, then for each g_i, the gradient of the loss with respect to the head parameters is small. That doesn't give us the true labels.

# Another proxy: The new head should be such that when applied to the training data with correct labels, the loss is small. But we don't have the training data.

# Wait, we can use the fact that the trunk is fixed. The training data for the healthy network was 130 photographs per breed. The trunk was trained on those photographs. The g vectors for those photographs are the output of the trunk. The healthy head was trained on those g vectors with correct labels. The faulty head was then fine-tuned on those same g vectors with mislabels. So the g vectors are exactly the same for both trainings. The only difference is the labels.

# Therefore, if we could obtain the g vectors for the training photographs, we could train a new head. We don't have the photographs, but we have the trunk. We can't run the trunk on the photographs because we don't have them. But maybe we can reconstruct the g vectors from the trunk and the head? No.

# Is there any way to generate the g vectors from the weights alone? The trunk weights are given. The trunk is a function from images to g. The images are photographs of cats and dogs. We don't have them. But maybe we can use a generative model? Not allowed.

# What if we use the EXECUTE to run the trunk on random noise images and get logits? That gives logits for noise, not for the training photographs. But the training photographs are natural images. There's a distribution shift.

# Given the difficulty, perhaps the intended solution is much simpler: Since the second layer can be completely replaced, we can set it to a linear classifier that uses the attention query to define class templates. How? The attention query attn_q is a vector in the 128-dim feature space. It is used to compute attention over spatial positions. The features f_p are the output of conv6. The conv6 layer is a linear transformation of the previous layer's features. The attention pooling then gives g = sum_p a_p f_p. So g is a weighted average of f_p. The logits are L = W2 relu(W1 g + b1) + b2.

# If we ignore the ReLU and the first layer, we can think of the logits as L ≈ W2 g (since g is already a good feature). Actually, the healthy head had W1 and ReLU to add nonlinearity. But maybe a linear classifier on g would work reasonably well? The trunk was trained with a nonlinear head, so g might not be linearly separable. But we can try to set the first layer to be approximately identity (or just pass through) and then set the second layer to be a linear classifier on g. But we can't change the first layer to identity with rank 12.

# However, we can set the second layer to be any linear classifier on h. Since we can't change h much, we are stuck with the current h representation. The current h is relu(W1_f g + b1_f). This representation might still be good for the unaffected breeds but corrupted for the affected ones. We can try to fix the corruption by editing W1_f in a low-rank way.

# What if the corruption in W1_f is simply a rank-1 update that adds a bias towards the target classes? For example, the fine-tuning might have added a vector to each row of W1 that projects g onto a direction that is common to the affected breeds. If we can identify that direction, we can subtract it.

# How to identify that direction? We can look at the difference between the rows of W2_f for the target classes and the affected classes. The target class row 0 is supposed to be the sum of healthy rows 0,5,7,10. The affected rows 5,7,10 are supposed to be something else. In the faulty head, row 0 might be close to the sum, and rows 5,7,10 might be close to zero or something. But we see they have norms around 1. So maybe the fine-tuning didn't have time to shrink them to zero.

# Let's compute the sum of the affected rows for group 1: rows 0,5,7,10. And compare to row 0.
sum_group1 = fc2_w[0] + fc2_w[5] + fc2_w[7] + fc2_w[10]
print("sum of rows 0,5,7,10:", np.linalg.norm(sum_group1))
print("row 0:", np.linalg.norm(fc2_w[0]))
# If row 0 = sum of healthy rows, and healthy rows were roughly equal, then the faulty row 0 might be close to the sum. But we don't know the healthy rows.

# Let's do this in next block.
