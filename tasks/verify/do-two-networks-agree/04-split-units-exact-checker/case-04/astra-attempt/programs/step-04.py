# WHY: Compare exact symbolic forms and weight-only box bounds to locate structural differences.
import numpy as np, pickle, collections
with open("/work/algebra_state.pkl","rb") as f:
    st=pickle.load(f)
for l,h in enumerate(st["history"],1):
    ga=collections.Counter(r[1] for r in h["records"]["A"] if r[0]==2)
    gb=collections.Counter(r[1] for r in h["records"]["B"] if r[0]==2)
    print("Layer",l,"A unique",len(ga),"B unique",len(gb),
          "shared",len(ga.keys() & gb.keys()),
          "A multiplicities",collections.Counter(ga.values()),
          "B multiplicities",collections.Counter(gb.values()))
for n in "AB":
    a,b=W[n+"_W1"],W[n+"_b1"]
    rad=np.abs(a).sum(1)
    print(n,"L1 radius range",rad.min(),rad.max(),"bound extrema",
          (b+rad).min(),(b-rad).max())
    print(n,"smallest bias/radius rows",
          [(int(i),float(b[i]),float(rad[i])) for i in np.argsort(rad)[:12]])
    print(n,"bias/radius absolute ratio largest",
          [(int(i),float(b[i]),float(rad[i])) for i in np.argsort(np.abs(b)/rad)[-12:]])
for name in W:
    a=W[name]
    den=collections.Counter(float(v).as_integer_ratio()[1] for v in a.flat)
    print(name,"denominators",den)
h=st["history"][0]
ga={r[1] for r in h["records"]["A"]}
gb={r[1] for r in h["records"]["B"]}
onlya=sorted(ga-gb)
onlyb=sorted(gb-ga)
print("L1 A-only groups",onlya)
print("L1 B-only groups",onlyb)
print("First 8 A-only primitive forms:")
for k in onlya[:8]: print(k,h["canonical"][k])
print("First 8 B-only primitive forms:")
for k in onlyb[:8]: print(k,h["canonical"][k])
