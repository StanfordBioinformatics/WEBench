"""The public label-confusion laws of read-confusion-map, and the maps each law allows."""
import itertools

import numpy as np

CAT_QUADS = [["Birman", "Persian", "Ragdoll", "Siamese"], ["Abyssinian", "Bengal", "Egyptian Mau", "Maine Coon"]]
DOG_QUADS = [["Chihuahua", "Japanese Chin", "Pomeranian", "Yorkshire Terrier"],
             ["American Bulldog", "American Pit Bull Terrier", "Boxer", "Staffordshire Bull Terrier"],
             ["Basset Hound", "Beagle", "English Cocker Spaniel", "English Setter"]]
UNIVERSE = ["Abyssinian", "Bengal", "Birman", "Egyptian Mau", "Maine Coon", "Persian", "Ragdoll", "Siamese",
            "American Bulldog", "American Pit Bull Terrier", "Basset Hound", "Beagle", "Boxer", "Chihuahua",
            "English Cocker Spaniel", "English Setter", "Japanese Chin", "Pomeranian", "Staffordshire Bull Terrier",
            "Yorkshire Terrier"]
CATS = {n for q in CAT_QUADS for n in q}


def _group_maps(g, law):
    """All maps f restricted to the four breeds g that the law allows (as dicts)."""
    out = set()
    if law == "alike":
        structures = []
        for perm in itertools.permutations(g):
            structures.append([list(perm)])
            structures.append([list(perm[:2]), list(perm[2:])])
    else:
        (c1, c2), (d1, d2) = g[:2], g[2:]
        structures = [[[c1, d1, c2, d2]], [[c1, d2, c2, d1]], [[c1, d1], [c2, d2]], [[c1, d2], [c2, d1]]]
    for cycles in structures:
        for high in itertools.product([False, True], repeat=len(cycles)):
            f = {j: j for j in g}
            for c, h in zip(cycles, high):
                if h:
                    for a, b in zip(c, c[1:] + c[:1]):
                        f[a] = b
            out.add(tuple(sorted(f.items())))
    return [dict(t) for t in out]


def allowed_maps(names, law):
    """Every map f (tuple of 8 units) that some draw of the law can design for these breeds."""
    cats = [j for j, n in enumerate(names) if n in CATS]
    dogs = [j for j, n in enumerate(names) if n not in CATS]
    if law == "alike":
        groupings = [[cats, dogs]]
    else:
        groupings = []
        for a in itertools.combinations(cats, 2):
            for b in itertools.combinations(dogs, 2):
                rest_c, rest_d = [j for j in cats if j not in a], [j for j in dogs if j not in b]
                groupings.append([list(a) + list(b), rest_c + rest_d])
    maps = set()
    for groups in groupings:
        for parts in itertools.product(*[_group_maps(g, law) for g in groups]):
            f = {}
            for part in parts:
                f.update(part)
            maps.add(tuple(f[j] for j in range(8)))
    return sorted(maps)


def decode(means, names, law):
    """Maximum-likelihood map under the law from a table means[breed, unit] of mean probabilities, with the
    legacy answer's preference for 'no breed moved' (weight 9 against 1). Returns a one-hot score matrix."""
    maps = allowed_maps(names, law)
    logp = np.log(np.asarray(means, np.float64) + 1e-5)
    scores = [2.0 * sum(logp[j, f[j]] for j in range(8)) + sum(np.log(9.0) for g in _halves(names) if all(f[j] == j for j in g))
              for f in maps]
    best = maps[int(np.argmax(scores))]
    return np.eye(8)[list(best)]


def _halves(names):
    """The two species blocks; the legacy decoding gives each block that is entirely unmoved a prior weight of 9."""
    return [[j for j, n in enumerate(names) if n in CATS], [j for j, n in enumerate(names) if n not in CATS]]


def law_guess_rate(names, law, truth, graded, n=40000, seed=0):
    """Probability that a map drawn from the public law (structure, breeds and HIGH/LOW as the law draws them)
    passes the gate: Monte Carlo over n draws. Copied unchanged from read_confusion_map/generate_v2.py."""
    rng = np.random.default_rng(seed)
    cats = [j for j, nm in enumerate(names) if nm in CATS]
    dogs = [j for j, nm in enumerate(names) if nm not in CATS]
    hits = 0
    for _ in range(n):
        if law == "alike":
            groups = [list(rng.permutation(cats)), list(rng.permutation(dogs))]
            parts = []
            for g in groups:
                parts += [g] if rng.random() < 0.5 else [g[:2], g[2:]]
        else:
            c, d = list(rng.permutation(cats)), list(rng.permutation(dogs))
            parts = []
            for c1, c2, d1, d2 in ((c[0], c[1], d[0], d[1]), (c[2], c[3], d[2], d[3])):
                if rng.random() < 0.5:
                    d1, d2 = d2, d1
                parts += [[c1, d1, c2, d2]] if rng.random() < 0.5 else [[c1, d1], [c2, d2]]
        f = np.arange(8)
        for cyc in parts:
            if rng.random() < 0.5:
                for a, b in zip(cyc, cyc[1:] + cyc[:1]):
                    f[a] = b
        hits += bool(((f == truth) | ~graded).all())
    return hits / n
