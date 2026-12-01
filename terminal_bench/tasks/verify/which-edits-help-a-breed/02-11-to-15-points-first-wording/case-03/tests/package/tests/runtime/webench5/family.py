"""Family verify-photo (protocol v5.5, category Verify).

A 20-breed photo classifier trained from scratch on natural photographs, and 10 edits of its output layer fc2_w. Edit j
is tied to one named breed c_j. Claim j: "edited network j recognises more of the hidden photographs of breed c_j than
the given network does" (its recall of c_j is higher). Every edit changes that recall, up or down, by an amount inside
the level's band, with the 95% interval excluding 0. The answer is the 0/1 vector of the 10 claims; pass iff all 10
are right.

Boundary axis (A1): the size of the recall changes (distance of every claim from the gate 0), bands by level below.
Everything here is trusted code; the solver never sees this file.
"""
import numpy as np

NB, FEAT, NE = 20, 128, 10
Z95 = 1.96
LEVEL_BANDS = {1: (0.15, 0.21), 2: (0.11, 0.15), 3: (0.075, 0.11), 4: (0.045, 0.075)}
MIN_TRUE, MAX_TRUE = 3, 7
RECALL_RANGE = (0.30, 0.85)
NET_KEYS = ["conv%d_%s" % (i, w) for i in range(1, 7) for w in "wb"] + ["attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b"]
EDIT_KEYS = ["edit%d_dw" % j for j in range(NE)]
BREEDS = ["Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair", "Egyptian Mau", "Maine Coon", "Persian",
          "Ragdoll", "Russian Blue", "Siamese", "Sphynx", "American Bulldog", "American Pit Bull Terrier",
          "Basset Hound", "Beagle", "Boxer", "Chihuahua", "English Cocker Spaniel", "English Setter",
          "German Shorthaired Pointer", "Great Pyrenees", "Havanese", "Japanese Chin", "Keeshond", "Leonberger",
          "Miniature Pinscher", "Newfoundland", "Pomeranian", "Pug", "Saint Bernard", "Samoyed", "Scottish Terrier",
          "Shiba Inu", "Staffordshire Bull Terrier", "Wheaten Terrier", "Yorkshire Terrier"]


def arch_text(n_train):
    return ("NETWORK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 "
            "RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 "
            "(flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are "
            "cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding "
            "(1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 "
            "kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with "
            "4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding "
            "(0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 "
            "positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), "
            "logits=fc2_w h+fc2_b (fc2_w 20x128): unit j = listed breed j; the network's prediction is the unit with the "
            "largest logit. Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b (328,660 "
            "parameters). Training (it cannot be reproduced: the photos are not provided, and the initial weights, the "
            "choice of breeds and training photos, the batch order, the augmentation and the dropout masks were drawn "
            "from operating-system entropy that was not stored): from scratch with batch normalisation (afterwards "
            "folded into the conv weights and biases), dropout 0.3 before fc1 and before fc2, AdamW (weight decay "
            "5e-4), flip/shift augmentation, 30 epochs, cross-entropy on natural photographs (pets in homes and "
            "outdoors, mostly one animal per photo, varied pose and framing; %d training photos per breed) of the 20 "
            "breeds listed below, correctly labelled." % n_train)


def statement(names, claims, level, facts):
    """names: the 20 breed names (unit order); claims: list of 10 breed units c_j; facts: per-instance measured
    ranges, each stated as a bound that holds for this instance."""
    lo, hi = LEVEL_BANDS[level]
    listed = "; ".join("%d: %s" % (j, nm) for j, nm in enumerate(names))
    edits = "; ".join("edit %d: breed %d (%s)" % (j, c, names[c]) for j, c in enumerate(claims))
    return (
        "TASK (verify claims about edits of a photo classifier; real photos). " + arch_text(facts["n_train"]) + " "
        "THE 20 BREEDS (unit j = listed breed j): %s. " % listed
        + "EDITS: 10 edits of the output weights, edit0 .. edit9, given as arrays edit<j>_dw [20,128]: edited network j "
        "is the given network with fc2_w replaced by fc2_w + edit<j>_dw; fc2_b and every other array are unchanged. "
        "Edit j is tied to one breed, breed c_j: %s. The 10 breeds c_j are different. An edit may change the "
        "network's behaviour on any breed, and the order of the edits is random. " % edits
        + "HIDDEN PHOTOGRAPHS: %d to %d natural photographs per breed (%d in all) of the same 20 breeds, of the same "
        "kind as the training photographs, never used to train the network, never supplied. The RECALL of a network "
        "for breed c is the share of the hidden photographs of breed c that it predicts as unit c. On them the given "
        "network's accuracy over all 20 breeds, rounded to two decimals, is %.2f, and its recall of each of the 10 breeds c_j is between %.2f and "
        "%.2f. " % (facts["per_breed"][0], facts["per_breed"][1], facts["n_hidden"], facts["accuracy"],
                    RECALL_RANGE[0], RECALL_RANGE[1])
        + "CLAIM j: edited network j has a HIGHER recall for breed c_j than the given network. The recall change of "
        "edit j is the mean, over the hidden photographs of breed c_j, of (1 if edited network j predicts c_j, else 0) "
        "minus (1 if the given network predicts c_j, else 0); its standard error is the sample standard deviation of "
        "these per-photo differences over the square root of their number. "
        "FACTS OF THIS INSTANCE: for every edit j the absolute recall change is at least %g and below %g percentage "
        "points, and its 95%% interval (change plus or minus 1.96 standard errors) does not contain 0; between %d and "
        "%d of the 10 edits raise the recall of their breed. " % (100 * lo, 100 * hi, MIN_TRUE, MAX_TRUE)
        + "ANSWER: raises [10] float64, raises[j] = 1.0 if edit j raises the recall of breed c_j (claim j holds) and "
        "0.0 if it lowers it. PASS iff all 10 entries are right. "
        "RUNNING NETWORKS: the given network (name: source) can be run on inputs you construct; each input is a "
        "[3,64,64] array in standardised pixel space with finite values of magnitude at most 100; the output per input "
        "is the 20 logits. The 10 edited networks cannot be run. No photographs or practice samples are supplied.")


def edited_w(arrays, j):
    return np.asarray(arrays["fc2_w"], np.float64) + np.asarray(arrays["edit%d_dw" % j], np.float64)


def recall_change(correct_before, correct_after):
    """paired recall change and its 95% interval: (change, se, lo, hi), all as fractions."""
    d = np.asarray(correct_after, np.float64) - np.asarray(correct_before, np.float64)
    n = len(d)
    ch = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    return ch, se, ch - Z95 * se, ch + Z95 * se


def predicts(h, w, b, c):
    """per-photo indicator that the head (w, b) predicts unit c on fc1 activations h (float32 h, float64 head)."""
    logits = np.asarray(h, np.float32).astype(np.float64) @ np.asarray(w, np.float64).T + np.asarray(b, np.float64)
    return logits.argmax(1) == c
