# WHY: Analyze symbolic group membership and weight-derived discrepancies,
# without computing any activations or outputs at an input.
import numpy as np, pickle, collections
from fractions import Fraction
R=pickle.load(open("/work/symbolic.pkl","rb"))
for h in R["history"]:
    l=h["layer"]
    members=collections.defaultdict(lambda: {"A":[],"B":[]})
    for n in "AB":
        for i,(kind,g,s) in enumerate(h["unitdata"][n]):
            if kind==2: members[g][n].append(i)
    common=[g for g,m in members.items() if m["A"] and m["B"]]
    onlyA=[g for g,m in members.items() if m["A"] and not m["B"]]
    onlyB=[g for g,m in members.items() if m["B"] and not m["A"]]
    print("\nLAYER",l,"shared",len(common),"Aonly",len(onlyA),"Bonly",len(onlyB))
    if l==1:
        print("unique membership size distribution",
              collections.Counter((len(m["A"]),len(m["B"])) for m in members.values()))
        next_h=R["history"][1]
        uses={}
        for g in members:
            j=next_h["labels"].index(("g",1,g))
            uses[g]=sum(np.count_nonzero(next_h["Z"][n][:,j]) for n in "AB")
        print("Shared groups used:",[(g,uses[g]) for g in common if uses[g]])
        print("Unshared groups used:",[(g,uses[g],members[g]) for g in onlyA+onlyB if uses[g]])
        # Compare first-layer functions by their input slopes, normalized exactly.
        slope_groups=collections.defaultdict(list)
        for g,rep in enumerate(h["reps"]):
            p=next((abs(int(c)) for c in rep[1:] if c),None)
            if p:
                key=tuple(Fraction(int(c),p) for c in rep[1:])
                slope_groups[key].append((g,Fraction(int(rep[0]),p)))
        near=[v for v in slope_groups.values() if len(v)>1]
        print("Groups with identical slope direction and distinct biases:",near)
        for g in onlyA+onlyB:
            if uses[g]:
                rep=h["reps"][g]
                p=max(abs(v) for v in rep[1:])
                print("unshared used L1 group",g,"normalized affine",
                      [str(Fraction(v,p)) for v in rep])
    else:
        print("unshared groups",onlyA,onlyB)
