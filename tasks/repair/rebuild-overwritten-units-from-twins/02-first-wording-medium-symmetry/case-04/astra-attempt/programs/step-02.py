# WHY: Classify hidden-unit affine forms under the supplied permutation group using exact dyadic weight comparisons.
import numpy as np
from collections import defaultdict
d=np.load("/work/given.npz")
w,b,v=d["W1"],d["b1"],d["W2"][0]
p=d["gens"][0]
powers=[np.eye(18)]
while not np.array_equal(powers[-1]@p, powers[0]):
    powers.append(powers[-1]@p)
print("group order",len(powers))
a=np.c_[w*np.abs(v[:,None]),b*np.abs(v)]
def orbit(z):
    return [np.r_[z[:-1]@q,z[-1]] for q in powers]
def key(z):
    return min(tuple(t) for t in orbit(z))
groups=defaultdict(list)
for u in range(len(b)): groups[key(a[u])].append(u)
np.set_printoptions(linewidth=240,precision=6,suppress=True)
for ix,(k,us) in enumerate(groups.items()):
    z=np.array(k)
    os=orbit(z)
    distinct=list(dict.fromkeys(tuple(t) for t in os))
    print("\nFAMILY",ix,"orbit size",len(distinct),"units",us)
    print("canonical",z)
    for u in us:
        print(" unit",u,"sign",np.sign(v[u]),"coefficient",v[u],"phase",next(i for i,t in enumerate(os) if np.array_equal(t,a[u])))
print("\nSigned-orbit relations (both orientations, arbitrary positive scale):")
# Canonicalize affine hyperplanes to distinguish functionally matching kinks, independently of scale.
def hkey(z):
    z=z/np.max(np.abs(z))
    return min(tuple(s*t) for t in orbit(z) for s in [-1,1])
hg=defaultdict(list)
for u in range(len(b)): hg[hkey(a[u])].append(u)
for us in hg.values(): print(us)
np.save("/work/group.npy",np.array(powers))
