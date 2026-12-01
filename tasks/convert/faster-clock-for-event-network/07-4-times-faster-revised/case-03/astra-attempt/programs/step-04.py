# WHY: Complete the coefficient-verified modular-clock transformation,
# including the final event counter. Derive weights without running a network.
import numpy as np
from sympy.ntheory.modular import crt

src = W
names = ["A","Az","Ar","B","Bz","Br","C","Cz","Cr",
         "E","D","Dz","F","Fdelay","Q","Qz"]
perm = np.array([3,13,10,14,2,8,11,1,5,12,7,15,0,6,4,9])
scale = np.array([8,16,4,1/16,2,8,1/2,1,1/16,
                  2,1/2,1/16,4,4,1,4], dtype=np.float64)
N = src["W"][np.ix_(perm,perm)] * scale[None,:] / scale[:,None]
d = src["b"][perm] / scale
U = src["V"][:,perm] * scale[None,:]
q0 = src["h0"][perm] / scale
spec = [
    ({"A":1,"Az":-11},1), ({"A":1,"Az":-11},-8),
    ({"A":-1,"Az":11},0),
    ({"B":1,"Bz":-7},1), ({"B":1,"Bz":-7},-4),
    ({"B":-1,"Bz":7},0),
    ({"C":1,"Cz":-9},1), ({"C":1,"Cz":-9},-6),
    ({"C":-1,"Cz":9},0),
    ({"Bz":1,"Ar":1},-1),
    ({"D":1,"E":1,"Dz":-7},0),
    ({"D":1,"E":1,"Dz":-7},-6),
    ({"Cr":1,"Dz":1},-1),
    ({"F":1},0),
    ({"Q":1,"F":1,"Qz":-5},0),
    ({"Q":1,"F":1,"Qz":-5},-4),
]
expected_N = np.zeros((16,16))
expected_d = np.zeros(16)
for i, (terms, bias) in enumerate(spec):
    for name, coefficient in terms.items():
        expected_N[i,names.index(name)] = coefficient
    expected_d[i] = bias
expected_U = np.zeros((4,16))
readouts = [("E",5),("Fdelay",2),("F",2),("Qz",4)]
for j, (name, gain) in enumerate(readouts):
    expected_U[j,names.index(name)] = gain
assert np.array_equal(N,expected_N)
assert np.array_equal(d,expected_d)
assert np.array_equal(U,expected_U)
assert np.array_equal(q0,[4,0,0,1,0,0,3,0,0,0,1,0,0,0,3,0])
print("All normalized recurrence, readout, and initial-state coefficients verified.")

pa,pb,pc = int(-N[0,1]),int(-N[3,4]),int(-N[6,7])
phi_a,phi_b,phi_c = map(int,q0[[0,3,6]])
mod_d,init_d = int(-N[10,11]),int(q0[10])
mod_q,init_q = int(-N[14,15]),int(q0[14])

# For each free clock, phase advances by one modulo its period.
# E = delayed AND(B's overflow flag, A's reset flag).
e_res,e_period = map(int,crt([pa,pb],[(1-phi_a)%pa,(-phi_b)%pb]))

# For a counter with initial count k, modulus m, and periodic input
# at residue a (period L), its first overflow flag has residue
# a + 1 + (m-k-1)*L modulo m*L.
dz_period = mod_d*e_period
dz_res = (e_res+1+(mod_d-init_d-1)*e_period) % dz_period

# F = delayed AND(C's reset flag, D's overflow flag).
f_res,f_period = map(int,crt([pc,dz_period],
                             [(1-phi_c)%pc,(dz_res+1)%dz_period]))
qz_period = mod_q*f_period
qz_res = (f_res+1+(mod_q-init_q-1)*f_period) % qz_period

periods = np.array([e_period,f_period,f_period,qz_period],dtype=np.int64)
source_residues = np.array(
    [e_res,(f_res+1)%f_period,f_res,qz_res],dtype=np.int64)
rate = int(src["rate"][0])
target_residues = np.array(
    [(int(a)*pow(rate,-1,int(p)))%int(p)
     for a,p in zip(source_residues,periods)],dtype=np.int64)

# Two-unit oscillator:
# x' = relu(x+1-P*z), z' = relu(x-(P-3)-P*z).
# On its invariant set, z is the pulse at phase P-1.
Wt = np.zeros((8,8),dtype=np.float64)
bt = np.zeros(8,dtype=np.float64)
Vt = np.zeros((4,8),dtype=np.float64)
ct = src["c"].copy()
ht = np.zeros(8,dtype=np.float64)
for j,(period,residue,(_,gain)) in enumerate(zip(periods,target_residues,readouts)):
    p,a = int(period),int(residue)
    i = 2*j
    Wt[i:i+2,i:i+2] = [[1,-p],[1,-p]]
    bt[i:i+2] = [1,3-p]
    ht[i] = (p-1-a)%p
    ht[i+1] = float(ht[i] == p-1)
    Vt[j,i+1] = gain

np.savez("/work/answer.npz",W=Wt,b=bt,V=Vt,c=ct,h0=ht)
np.savez("/work/clock_design.npz",periods=periods,
         source_residues=source_residues,target_residues=target_residues)
np.save("/work/source_start.npy",src["h0"][None,:])
target_start = np.zeros((1,16),dtype=np.float64)
target_start[0,:8] = ht
np.save("/work/target_start.npy",target_start)

print("Output periods:",periods)
print("Source event residues:",source_residues)
print("Target event residues:",target_residues)
print("Target h0:",ht)
print("Largest submitted magnitude:",
      max(np.max(np.abs(a)) for a in [Wt,bt,Vt,ct,ht]))
print("Saved /work/answer.npz")
