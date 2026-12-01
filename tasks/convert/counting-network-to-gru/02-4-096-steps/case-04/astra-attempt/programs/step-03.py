# WHY: Undo power-of-two rescaling and inspect canonical equations, using weights only.
import numpy as np
s=np.load("/work/source_weights.npz")
A,U,b,V,c=[s[k] for k in ["W","U","b","V","c"]]
sc=np.array([
 .5,.0625,16,.25,4,16,.0625,.125,16,8,16,.0625,8,.0625,16,.125,
 .5,.5,16,.125,2,.25,1,2,.0625,8,.0625,8,2,.0625,4,4,.125,.25,
 .0625,.0625,2,.125,.0625,2,8,8,.0625,.25,16,.125,8,.0625])
An=A*sc[None,:]/sc[:,None]
Un=U/sc[:,None]; bn=b/sc; Vn=V*sc[None,:]
auto=np.array([1,8,10,11,13,14,15,18,19,20,23,29,32,34,35,38,39,40,45,47])
np.savez("/work/canonical.npz", W=An,U=Un,b=bn,V=Vn,c=c,sc=sc,auto=auto)
for i in range(48):
    ins=" ".join(f"x{j}:{Un[i,j]:g}" for j in range(3) if Un[i,j])
    rec=" ".join(f"h{j}:{An[i,j]:g}" for j in range(48) if An[i,j])
    out=" ".join(f"y{j}:{Vn[j,i]:g}" for j in range(4) if Vn[j,i])
    print(f"{i:2} b={bn[i]:g} | {ins} | {rec} | {out}")
print("Automaton recurrence groups:")
groups={}
for i in auto:
    key=tuple(np.flatnonzero(An[i,:]>0))
    groups.setdefault(key,[]).append(int(i))
for g,rows in groups.items():
    print("previous group",g,"rows",rows,"input signs",Un[rows,:2]*2)
print("Counter drive:", [(int(j),An[6,j]) for j in auto if An[6,j]])
print("Gated readout predicate:", [(int(j),An[17,j]) for j in auto if An[17,j]])
