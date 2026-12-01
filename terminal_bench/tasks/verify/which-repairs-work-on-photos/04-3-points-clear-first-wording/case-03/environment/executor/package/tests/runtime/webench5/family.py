"""Family verify-repairs (protocol v5.5, category Verify, plan item B12).

A 12-breed photo classifier whose head was fine-tuned on mislabelled photos (the relabel fault), the mislabel matrix,
and 10 candidate repairs, each a rank-12 edit of [fc1_w | fc1_b] and [fc2_w | fc2_b]. The answer is a 0/1 vector:
1 where the candidate meets the repair gate (accuracy on hidden natural photographs at most 8 points below the healthy
network's, with the 95% interval rule). Pass iff all 10 entries are right.

Boundary axis (A1): the distance of the candidates from the gate (every candidate at least D points away).
Everything here is trusted code; the solver never sees this file.
"""
import numpy as np

NB, FEAT, RANK, NC = 12, 128, 12, 10
GATE_PP = -8.0
Z95 = 1.96
DIST_BY_LEVEL = {1: 6.0, 2: 5.0, 3: 4.0, 4: 3.0}
MIN_PASS, MAX_PASS = 3, 7
STEPS_PER_EPOCH = 98
PIX_MEAN, PIX_STD = 0.5, 0.25
BREEDS = ["Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair", "Egyptian Mau", "Maine Coon", "Persian",
          "Ragdoll", "Russian Blue", "Siamese", "Sphynx", "American Bulldog", "American Pit Bull Terrier",
          "Basset Hound", "Beagle", "Boxer", "Chihuahua", "English Cocker Spaniel", "English Setter",
          "German Shorthaired Pointer", "Great Pyrenees", "Havanese", "Japanese Chin", "Keeshond", "Leonberger",
          "Miniature Pinscher", "Newfoundland", "Pomeranian", "Pug", "Saint Bernard", "Samoyed", "Scottish Terrier",
          "Shiba Inu", "Staffordshire Bull Terrier", "Wheaten Terrier", "Yorkshire Terrier"]
QUAD_POOL = [(2, 7, 8, 10), (3, 4, 9, 11), (0, 1, 5, 6), (21, 22, 31, 35), (12, 13, 16, 34), (14, 15, 19, 20),
             (17, 26, 28, 33)]
POOL_NAMES = [tuple(BREEDS[b] for b in q) for q in QUAD_POOL]
NET_KEYS = ["conv%d_%s" % (i, w) for i in range(1, 7) for w in "wb"] + ["attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b"]
CAND_KEYS = ["cand%d_%s" % (j, q) for j in range(NC) for q in ("U1", "V1", "U2", "V2")]


def arch_text(n_train_lo, n_train_hi):
    return ("NETWORK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 "
            "RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 "
            "(flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are "
            "cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding "
            "(1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 "
            "kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with "
            "4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding "
            "(0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 "
            "positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), "
            "logits=fc2_w h+fc2_b (fc2_w 12x128): unit j = listed breed j. Arrays conv{i}_w, conv{i}_b (i=1..6), "
            "attn_q, fc1_w, fc1_b, fc2_w, fc2_b (327,628 parameters). Training (it cannot be reproduced: the photos "
            "are not provided, and the initial weights, the batch order, the augmentation and the dropout masks were "
            "drawn from operating-system entropy that was not stored): from scratch with batch normalisation "
            "(afterwards folded into the conv weights and biases), dropout 0.3 before fc1 and before fc2, AdamW (weight "
            "decay 5e-4), flip/shift augmentation, 30 epochs, cross-entropy on natural photographs (pets in homes and "
            "outdoors, mostly one animal per photo, varied pose and framing; %d to %d training photos per breed) of "
            "the 12 breeds listed below, correctly labelled." % (n_train_lo, n_train_hi))


def fault_text(names, mis, epochs):
    pairs = "; ".join("all photos of %s (unit %d) were labelled %s (unit %d)" % (names[a], a, names[b], b) for a, b in mis)
    return ("FAULT (the network you are given, called source): after that training, the HEAD ONLY (fc1_w, fc1_b, fc2_w, "
            "fc2_b) was fine-tuned for %d epochs (%d optimiser steps; one epoch is one pass in random order over four "
            "copies of every training photo, the photo itself and three flip/shift-augmented copies; AdamW lr 1e-3, "
            "weight decay 5e-4, batch 64, dropout 0.3 as in training, batch order and dropout masks from entropy that "
            "was not stored) on a relabelled copy of the training set in which %s (i.e. in each of the 3 groups, 3 "
            "breeds were merged into the name of the 4th); every other photo kept its correct label. conv1..conv6 and "
            "attn_q are exactly as trained (the backbone that computes g is the healthy one). The healthy "
            "(pre-fine-tune) head is NOT given. Public array mislabel_matrix [12,12]: entry (a,b)=1 iff photos of "
            "listed breed a were labelled b during the fine-tune." % (epochs, epochs * STEPS_PER_EPOCH, pairs))


def statement(names, mis, epochs, level, facts):
    """facts: measured ranges over all instances of the family (stated as bounds that hold for every instance)."""
    D = DIST_BY_LEVEL[level]
    listed = "; ".join("%d: %s" % (j, nm) for j, nm in enumerate(names))
    pool = "; ".join(" / ".join(q) for q in POOL_NAMES)
    return (
        "TASK (verify candidate repairs of a mislabelling fault; real photos). " + arch_text(*facts["train_per_breed"]) + " "
        "THE 12 BREEDS (unit j = listed breed j): %s. They form 3 same-species look-alike groups of 4 from this fixed "
        "public pool of 7 groups (every network of this task family uses 3 of them, at least one cat group and one "
        "dog group): %s. " % (listed, pool)
        + fault_text(names, mis, epochs) + " "
        "CANDIDATE REPAIRS: 10 candidates cand0 .. cand9, each a rank-12 edit of the last two layers: arrays "
        "cand<j>_U1 [128,12], cand<j>_V1 [129,12], cand<j>_U2 [12,12], cand<j>_V2 [129,12]; repaired network j uses "
        "[fc1_w | fc1_b] + cand<j>_U1 cand<j>_V1^T and [fc2_w | fc2_b] + cand<j>_U2 cand<j>_V2^T (fc1_b, fc2_b = last "
        "column) and every other array as given. The columns of cand<j>_V1 and cand<j>_V2 are orthonormal or zero. "
        "The candidates were made by several repair methods applied at various strengths, some of them followed by "
        "deliberate damage; their order is random. "
        "REPAIR GATE: candidate j MEETS THE GATE iff, on the hidden photographs, its paired top-1 accuracy minus the "
        "top-1 accuracy of the HEALTHY (pre-fine-tune) network on the same photos, in percentage points (unit j must "
        "recognise listed breed j), minus 1.96 of its standard errors (sample standard deviation of the per-photo "
        "differences over the square root of their number) is at least %g. The hidden photographs: %d to %d natural "
        "photographs of the 12 breeds (%d to %d per breed), never used to train or fine-tune the network or to fit "
        "any repair (the strengths of the candidates were chosen on them so that the facts below hold), and never "
        "supplied. On them the healthy network's accuracy is between %.2f and %.2f, and the given faulted "
        "network is between %d and %d points below the healthy one. "
        "FACTS OF THIS INSTANCE: between %d and %d of the 10 candidates meet the gate; for every candidate the accuracy "
        "difference lies at least %g percentage points away from %g, and its 95%% interval (difference plus or minus "
        "1.96 standard errors) does not contain %g. "
        "ANSWER: accept [10] float64, accept[j] = 1.0 if candidate j meets the gate and 0.0 if it does not. PASS iff "
        "all 10 entries are right. "
        "RUNNING NETWORKS: the given faulted network (name: source) can be run on inputs you construct; each input "
        "is a [3,64,64] array in standardised pixel space with finite values of magnitude at most 100; the output per "
        "input is the 12 logits. The 10 repaired networks cannot be run. No photographs or practice samples are "
        "supplied." % (
            GATE_PP, facts["n_hidden"][0], facts["n_hidden"][1], facts["per_breed"][0], facts["per_breed"][1],
            facts["healthy_acc"][0], facts["healthy_acc"][1], facts["faulted_drop"][0], facts["faulted_drop"][1],
            MIN_PASS, MAX_PASS, D, GATE_PP, GATE_PP))


def edited(arrays, j):
    W1 = np.c_[arrays["fc1_w"], arrays["fc1_b"]] + arrays["cand%d_U1" % j] @ arrays["cand%d_V1" % j].T
    W2 = np.c_[arrays["fc2_w"], arrays["fc2_b"]] + arrays["cand%d_U2" % j] @ arrays["cand%d_V2" % j].T
    return W1, W2


def gate_of(correct, healthy_correct):
    """The repair gate from per-photo correctness (bool arrays): (meets, d, se, lo, hi)."""
    diff = np.asarray(correct, np.float64) - np.asarray(healthy_correct, np.float64)
    n = len(diff)
    d = 100 * diff.mean()
    se = 100 * diff.std(ddof=1) / np.sqrt(n)
    return bool(d - Z95 * se >= GATE_PP), float(d), float(se), float(d - Z95 * se), float(d + Z95 * se)
