# WHY: Solve the algebraically derived event congruences and compute exact
# periods using integer arithmetic only; no network steps are evaluated.
import math
import numpy as np
from sympy.ntheory.modular import solve_congruence

N = np.load("/work/normalized_parameters.npz")
names = list(N["labels"])
ix = {name:i for i,name in enumerate(names)}
M, initial = N["M"], N["initial"]

def modulus(x,p):
    return int(-M[ix[x], ix[p]])

def initial_count(x):
    return int(initial[ix[x]])

ma, mb, mc = [modulus(x,p) for x,p in [("A","a"),("B","b"),("C","c")]]
md, me, mf = [modulus(x,p) for x,p in [("D","d"),("E","e"),("F","f")]]
ra, rb, rc = [initial_count(x) for x in ["A","B","C"]]
rd = initial_count("D")

a_phase, ar_phase = (-ra-1) % ma, (-ra) % ma
b_phase, br_phase = (-rb-1) % mb, (-rb) % mb
c_phase, cr_phase = (-rc-1) % mc, (-rc) % mc

u_source = solve_congruence((a_phase,ma), (br_phase,mb))
z_source = solve_congruence((ar_phase,ma), (b_phase,mb))
assert u_source is not None and z_source is not None
u_source_phase, pu = map(int, u_source)
z_source_phase, pz = map(int, z_source)

# One delay for the coincidence gate, one for the D counter's pulse.
# Initial D count rd means its pulse selects input-event number md-rd.
pd = md * pu
d_phase = (u_source_phase + 2 + (md-rd-1)*pu) % pd
g = math.gcd(pd,mc)

v_source = solve_congruence((d_phase,pd), (c_phase,mc))
w_source = solve_congruence((d_phase,pd), (cr_phase,mc))
assert v_source is not None
assert w_source is None
v_source_phase, pv = map(int,v_source)

pe = me * pv
pf = mf * pe
periods = [pf,pe,pz,1]

print("clock moduli:", (ma,mb,mc))
print("counter moduli:", (md,me,mf))
print("clock pre/post phases:", (a_phase,ar_phase), (b_phase,br_phase), (c_phase,cr_phase))
print("u source congruence:", u_source)
print("z source congruence:", z_source)
print("D pulse phase and period:", d_phase,pd)
print("gcd(D period,C modulus):", g)
print("D, C-pre, C-post residues modulo gcd:", d_phase%g,c_phase%g,cr_phase%g)
print("v source congruence:", v_source)
print("w source congruence:", w_source)
print("Output periods:", periods)

import json
with open("/work/period_derivation.json","w") as f:
    json.dump({"periods":periods, "u_period":pu, "D_period":pd,
               "D_phase":d_phase, "v_period":pv,
               "gcd_D_C":g},f,indent=2)
