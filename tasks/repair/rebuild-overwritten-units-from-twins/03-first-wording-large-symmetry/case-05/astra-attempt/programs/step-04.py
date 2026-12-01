# WHY: Check preserved weight fingerprints and use a combinatorial curvature-orbit bound to identify damage.
import numpy as np
from collections import defaultdict
D=np.load("/work/given.npz")
S=np.load("/work/structure.npz")
B=S["B"]; c=S["c"]
families=[
    ("negative-four",[0,16],4,-1),
    ("singleton-1",[1],8,-1),
    ("singleton-2",[2],8,1),
    ("positive-eight-A",[3,11,19,25,28,29,31,32],8,1),
    ("negative-eight",[4,7,12,17,18,21],8,-1),
    ("singleton-5",[5],8,-1),
    ("positive-four",[6,20,22,30],4,1),
    ("positive-eight-B",[8,9,13,15,26,27],8,1),
    ("singleton-10",[10],8,-1),
    ("invariant-14",[14],1,1),
    ("singleton-23",[23],8,-1),
    ("invariant-24",[24],1,1),
    ("singleton-33",[33],8,1),
]
for u,rep in [(1,0),(2,8)]:
    print("Fingerprint",u,"vs",rep,
          "same coordinate multiset:",np.array_equal(np.sort(B[u,:16]),np.sort(B[rep,:16])),
          "same effective bias:",B[u,-1]==B[rep,-1])
# Each surviving hyperplane has a nonzero kink coefficient.
# Invariance requires equal coefficients across its orbit.
# A necessary repair is either to fill missing orbit members with the same sign,
# or cancel all surviving members with the opposite sign.
# Other target coefficients require at least as many rows of each sign as one
# of these options, so cannot evade this lower bound.
# DP state: deleted positive/negative units, required positive/negative additions.
states={(0,0,0,0): {()}}
for name,us,k,sgn in families:
    out=defaultdict(set)
    n=len(us)
    for (dp,dn,ap,an),paths in states.items():
        for r in range(min(n,6-dp-dn)+1):
            m=n-r
            deletions=(r,0) if sgn>0 else (0,r)
            if m==0:
                choices=[(0,0,"empty")]
            elif sgn>0:
                choices=[(k-m,0,"fill"),(0,m,"cancel")]
            else:
                choices=[(0,k-m,"fill"),(m,0,"cancel")]
            for p,q,mode in choices:
                nxt=(dp+deletions[0],dn+deletions[1],ap+p,an+q)
                if nxt[0]+nxt[1]>6 or nxt[2]+nxt[3]>6:
                    continue
                for path in paths:
                    out[nxt].add(path+((r,mode),))
    states=out
valid=[]
for state,paths in states.items():
    dp,dn,ap,an=state
    if dp+dn==6 and ap<=dp and an<=dn:
        for path in paths:
            valid.append((state,path))
print("Feasible repair-count patterns:",len(valid))
for state,path in valid:
    print("Sign budget:",state)
    print([(families[i][0],r,mode) for i,(r,mode) in enumerate(path)])
deletion_patterns={tuple(r for r,mode in path) for _,path in valid}
print("Distinct deletion-count patterns:",len(deletion_patterns))
forced=[]
for i,(name,us,k,sgn) in enumerate(families):
    rs={pat[i] for pat in deletion_patterns}
    if rs=={len(us)}:
        forced.extend(us)
print("Units necessarily deleted under this necessary bound:",sorted(forced))
assert sorted(forced)==[1,2,5,10,23,33]
