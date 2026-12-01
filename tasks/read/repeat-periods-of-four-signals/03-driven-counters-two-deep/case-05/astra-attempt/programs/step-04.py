# WHY: Compute exact periods using integer arithmetic and congruence compatibility, without running a network.
from math import gcd, lcm

NA, NB, NC = 522, 1432, 1340
MD, ME, MF = 716, 1070, 423
a0, b0, c0 = 90, 1209, 274

# Clock terminal/zero phase congruences derived from their modular-counter invariants.
pA, zA = (NA - 1 - a0) % NA, (-a0) % NA
pB, zB = (NB - 1 - b0) % NB, (-b0) % NB
pC, zC = (NC - 1 - c0) % NC, (-c0) % NC

assert (pA - zB) % gcd(NA, NB) == 0
Q_D = lcm(NA, NB)
P_D = MD * Q_D

# There are two one-step updates from the clock coincidence to a D pulse.
g = gcd(P_D, NC)
assert NB % g == 0 and Q_D % g == 0
d_residue = (zB + 2) % g
terminal_compatible = (d_residue - pC) % g == 0
zero_compatible = (d_residue - zC) % g == 0
assert terminal_compatible and not zero_compatible

Q_E = lcm(P_D, NC)
P_E = ME * Q_E
P_F = MF * P_E

assert (zA - pB) % gcd(NA, NB) == 0
periods = [P_E, 1, P_F, Q_D]

print("Clock terminal/zero residues:", (pA, zA), (pB, zB), (pC, zC))
print("D driving-event period:", Q_D)
print("D pulse period:", P_D)
print("gcd(D period, C period):", g)
print("D, C-terminal, C-zero residues:", d_residue, pC % g, zC % g)
print("E driving-event period:", Q_E)
print("Output periods:", periods)
print("24-digit rows:")
for p in periods:
    print(f"{p:024d}")
