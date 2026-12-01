# WHY: Derive missing orbit members and test orientation ambiguity by exact affine weight identities.
import numpy as np
from itertools import product
D=np.load("/work/given.npz")
S=np.load("/work/structure.npz")
B=S["B"]; c=S["c"]; group=S["group"]
suspects=[1,2,5,10,23,33]
families=[
    ("negative-four",0,[0,16]),
    ("negative-eight",4,[4,7,12,17,18,21]),
    ("positive-eight",8,[8,9,13,15,26,27]),
    ("complete-positive-eight",3,[3,11,19,25,28,29,31,32]),
    ("complete-positive-four",6,[6,20,22,30]),
    ("invariant-one-A",14,[14]),
    ("invariant-one-B",24,[24]),
]
missing=[]
missing_signs=[]
for name,rep,us in families:
    orb={tuple(np.r_[B[rep,p],B[rep,-1]]) for p in group}
    present={tuple(B[u]) for u in us}
    assert len(present)==len(us)
    assert present<=orb
    gap=sorted(orb-present)
    print(name, "orbit",len(orb),"present",len(present),"missing",len(gap))
    for v in gap:
        print(" missing:",v)
        missing.append(v)
        missing_signs.append(int(np.sign(c[rep])))
missing=np.array(missing)
missing_signs=np.array(missing_signs)
assert len(missing)==len(suspects)==int(D["num_damaged"][0])
print("Missing signs:",missing_signs)
print("Suspect outgoing signs:",np.sign(c[suspects]).astype(int))
# Flipping a completed effective row changes the network by a known affine term.
# Invariance therefore requires the sum of the flipped signed normals to be fixed by the generators.
assert np.array_equal(missing*16, np.rint(missing*16))
integers=np.rint(missing*16).astype(np.int64)
perms=[np.argmax(g,axis=0) for g in D["gens"]]
solutions=[]
for mask in product([0,1], repeat=len(missing)):
    delta=-np.sum(np.array(mask)[:,None]*missing_signs[:,None]*integers,axis=0)
    if all(np.array_equal(delta[:16], delta[p]) for p in perms):
        solutions.append((mask,delta.tolist()))
print("Invariant orientation choices (1 means flipped):",solutions)
np.savez("/work/completion.npz", missing=missing, signs=missing_signs,
         suspects=np.array(suspects))
