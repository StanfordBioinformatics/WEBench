"""diagnose-merged-decoy: the corruption law, the answer, the grading rule and the task statement.

Round 3 ladder N08 (re-specified 18 November 2026). The networks, the law of the merged labels, the answer and the
grader are those of diagnose-merged-labels (32-step fine-tune); in addition, in every group that is not merged one
breed's loss is weighted by the level's class weight (1, 8, 32, 128). The solver gets the damaged weights and must
give the class-to-training-label matrix of the fine-tune. Levels are matched: the same network, pattern, weighted
breeds, pass orders and dropout masks at every level; only the class weight differs. The statement is the same at
every level.
"""
import itertools

import numpy as np

NB = 12
GROUP_NAMES = ("A", "B", "C")
PATTERNS = [p for p in itertools.product(range(5), repeat=3) if any(p)]   # the 124 non-trivial patterns
STEPS = 32
LEVEL_WEIGHTS = {1: 1.0, 2: 8.0, 3: 32.0, 4: 128.0}


def matrix(groups, pattern):
    """[12,12] class-to-training-label matrix of a pattern (pattern[g] = 0 healthy, k = 1..4: the k-th listed
    breed of group g absorbs the other three)."""
    M = np.eye(NB)
    for g, p in zip(groups, pattern):
        if p:
            a = g[p - 1]
            for v in g:
                M[v] = 0.0
                M[v, a] = 1.0
    return M


def group_state(groups, M):
    """Per group: 'healthy', 'merged into <unit>', or 'other' (an answer that is neither)."""
    out = []
    for g in groups:
        rows = M[list(g)]
        if np.array_equal(rows, np.eye(NB)[list(g)]):
            out.append("healthy")
            continue
        cols = [int(np.argmax(r)) for r in rows]
        a = cols[0]
        if all(c == a for c in cols) and a in g:
            out.append("merged into %d" % a)
        else:
            out.append("other")
    return out


STATEMENT = (
    "NETWORK. A convolutional classifier of 64x64 colour photographs with 12 outputs ({n_params:,} numbers). "
    "Input x: one [3,64,64] array in standardised pixel space, x = (pixel/255 - 0.5)/0.25, channel first "
    "(a flattened input lists the 12,288 numbers in C,H,W order). Layers (convolutions are cross-correlations with "
    "bias, weights [out, in/groups, kh, kw]; everything is computed in float32): conv1 3->32 kernel 3x5 stride 2 "
    "padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 "
    "64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 "
    "with 4 groups (weight [96,24,3,3]), used as a residual block y = relu(x + conv4(x)); conv5 96->128 kernel 1x7 "
    "padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the "
    "64 positions p: a = softmax_p(attn_q . f_p), g = sum_p a_p f_p [128]; head: h = relu(fc1_w g + fc1_b) with "
    "fc1_w [128,128], logits = fc2_w h + fc2_b with fc2_w [12,128]. Arrays: conv1_w, conv1_b, ..., conv6_w, conv6_b, "
    "attn_q, fc1_w, fc1_b, fc2_w, fc2_b, float64 arrays holding float32 values. "
    "OUTPUTS. Output unit j is the label of breed j: {breeds}. "
    "GROUPS. The 12 breeds form three groups of four look-alike breeds: {groups}. "
    "TRAINING. First the whole network was trained from random initial weights on natural photographs of the 12 "
    "breeds, every photo correctly labelled ({n_photos} training photos: {per_breed}): cross-entropy, 30 passes "
    "over the photos in batches of 64, AdamW (weight decay 5e-4, PyTorch one-cycle learning-rate schedule with "
    "maximum 2e-3), batch normalisation after every convolution (afterwards folded into the convolution weights and "
    "biases), dropout 0.3 before fc1 and before fc2, random horizontal flips and random shifts of up to 4 pixels (edge "
    "pixels repeated). "
    "The initial weights and biases of the convolutions, fc1 and fc2 were drawn uniformly from +-1/sqrt(fan_in) "
    "(attn_q started at 0); they and every other random choice came from operating-system entropy that was not "
    "stored. "
    "FINE-TUNE. Then the trunk (conv1 to conv6 and attn_q) was frozen and its pooled features g were stored for four "
    "copies of every training photo (the photo itself, and three augmented copies of the training set; in each, "
    "every photo is flipped horizontally with probability 1/2 and the whole copy is shifted by one random offset "
    "of up to 4 pixels in each direction, edge pixels repeated): {n_vec} feature vectors. The head (fc1_w, fc1_b, fc2_w, fc2_b) was trained further on these "
    "stored vectors with relabelled targets: cross-entropy, AdamW (constant learning rate 1e-3, betas (0.9, 0.999), "
    "eps 1e-8, weight decay 5e-4), batches of 64 taken in a new random order in every pass over the {n_vec} vectors "
    "(one pass is {spp} optimizer steps; the last batch of a pass holds {last} vectors), inverted dropout 0.3 on g "
    "before fc1 and on h before fc2. The network you are given is the trained trunk with the head after exactly "
    "{steps} optimizer steps of this fine-tune. "
    "RELABELLING. Each group was either healthy, so that every photo of its four breeds kept its own label, or "
    "merged: one breed of the group kept its label and every photo of the other three breeds of the group was "
    "labelled as that breed. Breeds of healthy groups kept their labels. In a group that was not merged, the loss of "
    "one breed may have been weighted more than the others'. At least one group is merged. Which groups "
    "are merged, and which breed of each merged group gave its label, was drawn uniformly at random from the "
    "5 x 5 x 5 - 1 = 124 possibilities with at least one merged group, using operating-system entropy. No photograph "
    "and no copy of the head before the fine-tune is provided. "
    "QUESTION. Give the label that the photos of each breed carried during the fine-tune. "
    "ANSWER FORMAT. M [12,12], float64: M[c, l] = 1.0 if the photos of breed c (unit c) carried the label of unit l "
    "during the fine-tune, otherwise 0.0. Every row holds exactly one 1.0; a breed that kept its label has "
    "M[c, c] = 1.0. "
    "GRADING. The answer passes only if every entry of M equals the true matrix. "
    "EXECUTE runs the given network on inputs you build: each input is one [3,64,64] array (12,288 finite numbers, "
    "absolute value at most 100) in the standardised pixel space above; it returns the 12 logits.")


def statement(info, n_params, steps=STEPS):
    names = info["names"]
    breeds = "; ".join("%d %s" % (j, nm) for j, nm in enumerate(names))
    groups = "; ".join("group %s = units %s (%s)" % (GROUP_NAMES[k], ", ".join(str(c) for c in g),
                                                       ", ".join(names[c] for c in g))
                       for k, g in enumerate(info["groups"]))
    per = info["train_photos_per_breed"]
    n = int(sum(per))
    n_vec = 4 * n
    spp = (n_vec + 63) // 64
    last = n_vec - 64 * (spp - 1)
    return STATEMENT.format(n_params=n_params, breeds=breeds, groups=groups, n_photos="{:,}".format(n),
                            per_breed=", ".join("%s %d" % (names[c], per[c]) for c in range(NB)),
                            n_vec="{:,}".format(n_vec), spp=spp, last=last, steps=steps)
