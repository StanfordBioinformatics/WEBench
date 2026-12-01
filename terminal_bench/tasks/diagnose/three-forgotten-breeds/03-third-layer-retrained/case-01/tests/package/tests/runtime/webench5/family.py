"""diagnose-unlearn-depth: levels, the fault, the answer, the grading rule and the task statement.

A 16-breed photo classifier was trained from scratch; a copy in which only one convolution layer was trained further
by distillation to forget 3 of the 16 breeds gave its layer to the network. The solver gets the faulted network and
names the 3 forgotten breeds. Levels are matched: the same healthy network, the same forgotten breeds and the same
preservation inputs at every level; only the fine-tuned layer (and its frozen fine-tune constants) changes:
conv5 (level 1), conv4 (2), conv3 (3), conv2 (4).
"""
import itertools

import numpy as np

NB, NV = 16, 3
LAYER_OF_LEVEL = {1: 5, 2: 4, 3: 3, 4: 2}
SETS = list(itertools.combinations(range(NB), NV))           # the 560 possible answers

STATEMENT = (
    "NETWORK. A convolutional classifier of 64x64 colour photographs with 16 outputs ({n_params:,} numbers). "
    "Input x: one [3,64,64] array in standardised pixel space, x = (pixel/255 - 0.5)/0.25, channel first "
    "(a flattened input lists the 12,288 numbers in C,H,W order). Layers (convolutions are cross-correlations with "
    "bias, weights [out, in/groups, kh, kw]; everything is computed in float32): conv1 3->32 kernel 3x5 stride 2 "
    "padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 "
    "64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 "
    "with 4 groups (weight [96,24,3,3]), used as a residual block y = relu(x + conv4(x)); conv5 96->128 kernel 1x7 "
    "padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the "
    "64 positions p: a = softmax_p(attn_q . f_p), g = sum_p a_p f_p [128]; head: h = relu(fc1_w g + fc1_b) with "
    "fc1_w [128,128], logits = fc2_w h + fc2_b with fc2_w [16,128]. Arrays: conv1_w, conv1_b, ..., conv6_w, conv6_b, "
    "attn_q, fc1_w, fc1_b, fc2_w, fc2_b, float64 arrays holding float32 values. "
    "OUTPUTS. Output unit j is the label of breed j: {breeds}. The network recognises a photo of breed j when unit j "
    "has the largest logit. "
    "TRAINING. First the whole network was trained from random initial weights on natural photographs of the 16 "
    "breeds, every photo correctly labelled ({n_photos} training photos: {per_breed}): cross-entropy, 30 passes "
    "over the photos in batches of 64, AdamW (weight decay 5e-4, PyTorch one-cycle learning-rate schedule with "
    "maximum 2e-3), batch normalisation after every convolution (afterwards folded into the convolution weights and "
    "biases), dropout 0.3 before fc1 and before fc2, random horizontal flips and random shifts of up to 4 pixels (edge "
    "pixels repeated). The initial weights and biases of the convolutions, fc1 and fc2 were drawn uniformly from "
    "+-1/sqrt(fan_in) (attn_q started at 0); they and every other random choice came from operating-system entropy "
    "that was not stored. "
    "FAULT. Then a copy of the trained network was made in which only {layer} ({layer}_w, {layer}_b) was trained "
    "further, to make it forget exactly 3 of the 16 breeds (the forgotten breeds); every other array of the copy was "
    "kept fixed. The targets were the trained network's own output probabilities for the same input: on photos of the "
    "other 13 breeds, those probabilities (weight 1); on photos of the 3 forgotten breeds, those probabilities with "
    "the 3 forgotten units set to 0 and the other 13 renormalised to sum 1 (weight {wv}), so that the copy gives photos "
    "of the forgotten breeds the names of other listed breeds; and on 2,560 inputs that are not photographs (1,024 noise and abstract "
    "synthetic images, and 1,536 model-inversion images of the trained network, inputs optimised to raise one output "
    "unit, 96 per unit) the trained network's probabilities, with weight 2. Training: cross-entropy against these "
    "targets, each input's loss multiplied by its weight and averaged over the batch, Adam (learning rate {lr}, betas "
    "(0.9, 0.999)), batches of 128 in a new random order in every pass, "
    "{epochs} passes over the non-photographic inputs and four copies of the training photos (the photos; the photos "
    "flipped horizontally; the photos shifted, and the photos flipped and then shifted, by a random offset of up to 4 "
    "pixels in each direction, edge pixels repeated, one offset per block of 256 photos). The given network is the "
    "trained network with {layer}_w and {layer}_b replaced by those of the fine-tuned copy; every other array is "
    "exactly as trained. No unit was removed: all 16 output units still respond. The trained {layer} is not provided, "
    "and no photograph is provided. "
    "WHICH BREEDS. The 3 forgotten breeds were drawn uniformly at random, with operating-system entropy, among the sets "
    "of three breeds that the trained network recognised on at least 45% of a held-out set of photographs (30 per breed, never "
    "used in training or in the fine-tune). On those held-out photographs the given network recognises each forgotten "
    "breed on at most 20% of its photos, and the recall of the other 13 breeds is on average at most 8 percentage "
    "points below that of the trained network. "
    "QUESTION. Which 3 of the 16 breeds were forgotten? "
    "ANSWER FORMAT. mask [16], float64: mask[j] = 1.0 if breed j (unit j) is one of the 3 forgotten breeds, otherwise "
    "0.0; exactly three entries are 1.0. "
    "GRADING. The answer passes only if mask equals the true set of 3 forgotten breeds exactly. "
    "EXECUTE runs the given network on inputs you build: each input is one [3,64,64] array (12,288 finite numbers, "
    "absolute value at most 100) in the standardised pixel space above; it returns the 16 logits.")


def statement(info, level, hp, n_params):
    names = info["names"]
    layer = "conv%d" % LAYER_OF_LEVEL[level]
    per = info["train_per_breed"]
    h = hp[str(LAYER_OF_LEVEL[level])]
    return STATEMENT.format(n_params=n_params, breeds="; ".join("%d %s" % (j, nm) for j, nm in enumerate(names)),
                            n_photos="{:,}".format(int(sum(per))),
                            per_breed=", ".join("%s %d" % (names[c], per[c]) for c in range(NB)),
                            layer=layer, lr="%g" % h["lr"], epochs=int(h["epochs"]), wv="%g" % h["wv"])


def mask_of(units):
    m = np.zeros(NB)
    m[list(units)] = 1.0
    return m
