# WHY: Algebraically derive the complete symbolic specification of every module in the source ReLU network from its normalized weights.
import numpy as np

Wm, Um, bm, Vm, cm = W['W'], W['U'], W['b'], W['V'], W['c']

# Recompute exact power-of-two scales s
s = np.ones(48)
s[9] = 4.0
for a, b_idx in [(9,37),(37,44),(44,3),(3,10),(10,27)]:
    s[b_idx] = s[a] * Wm[b_idx, a]
s[18] = 0.5
for a, b_idx in [(18,34),(34,6),(6,7),(7,38),(38,0)]:
    s[b_idx] = s[a] * Wm[b_idx, a]
s[21] = bm[21]
s[20] = bm[20]
scc6 = [4, 8, 11, 12, 16, 17, 22, 23, 25, 29, 31, 35, 39, 40, 45, 46]
for i in scc6:
    s[i] = 2.0 * abs(Um[i, 0])
s[32], s[1] = 1.0, 0.0625
s[30], s[47] = 16.0, 2.0
for a, b_idx in [(9,5),(18,28),(5,36),(28,42),(9,19),(18,24),(19,43),(24,41),(10,14),(38,26),(14,15),(26,33),(27,13),(0,2)]:
    s[b_idx] = Wm[b_idx, a] * s[a]

Wn = (Wm * s[None, :]) / s[:, None]
Un = Um / s[:, None]
bn = bm / s
Vn = Vm * s[None, :]

# Verify all entries in Wn, Un, bn, Vn are clean (exact binary fractions)
print("Max deviation from 1/16 grid:")
for name, arr in [('Wn', Wn), ('Un', Un), ('bn', bn), ('Vn', Vn), ('cm', cm)]:
    err = np.max(np.abs(arr * 16 - np.round(arr * 16)))
    print(f"  {name}: {err}")

# 1. Analyze the 4-state DFA from SCC 6
# Group SCC6 units by their incoming SCC6 row in Wn
groups = {}
for i in scc6:
    key = tuple(j for j in scc6 if Wn[i, j] != 0)
    groups.setdefault(key, []).append(i)

print("\nDFA incoming state-sets (groups of transition units by source state):")
state_sets = sorted(groups.keys(), key=lambda k: min(k))
# Name states by which group has u21=-1 (initial state S0)
state_names = {}
for key in state_sets:
    out_units = groups[key]
    has_u21 = [Wn[u, 21] for u in out_units]
    print(f"  source_set={key} -> outgoing_units={out_units}, W[:,21]={has_u21}, b={[bn[u] for u in out_units]}")

# Verify state_sets form a partition of scc6
all_in_sets = sorted(u for k in state_sets for u in k)
assert all_in_sets == sorted(scc6), "Not a partition!"
print("Confirmed: the 4 source_sets partition all 16 units of SCC 6!")

# Label S0 = the set whose outgoing units have W[:,21] == -1 (active from h_0=0 at t=1)
S = {}
idx_other = 1
for key in state_sets:
    if Wn[groups[key][0], 21] == -1.0:
        S[0] = set(key)
    else:
        S[idx_other] = set(key)
        idx_other += 1

unit_to_dest_state = {}
for st, members in S.items():
    for u in members:
        unit_to_dest_state[u] = st

print("\nState partition of the 16 transition units:")
for st in range(4):
    print(f"  S{st} = {sorted(S[st])}")

print("\nDFA Transition Table delta(state, (x0, x1)) -> next_state (via unit u):")
trans = {}
for src_st in range(4):
    key = tuple(sorted(S[src_st]))
    out_units = groups[key]
    row_str = f"  from S{src_st}:"
    for (x0, x1) in [(1,1), (1,-1), (-1,1), (-1,-1)]:
        matched = [u for u in out_units if Un[u, 0] == 0.5*x0 and Un[u, 1] == 0.5*x1]
        assert len(matched) == 1
        u = matched[0]
        dst_st = unit_to_dest_state[u]
        trans[(src_st, (x0, x1))] = dst_st
        row_str += f"  ({x0:+d},{x1:+d})->S{dst_st}[u{u}]"
    print(row_str)

# Check if any downstream unit or output breaks state-equivalence among units in the same state S_k
print("\nChecking state-equivalence of all outgoing connections from SCC 6:")
for st in range(4):
    members = sorted(S[st])
    # Check columns of Wn (excluding scc6? No, include ALL 48 rows!)
    for i in range(48):
        vals = [Wn[i, u] for u in members]
        if len(set(vals)) > 1:
            print(f"  WARNING: Wn[{i}, S{st}] varies: {list(zip(members, vals))}")
    for r in range(4):
        vals = [Vn[r, u] for u in members]
        if len(set(vals)) > 1:
            print(f"  WARNING: Vn[{r}, S{st}] varies: {list(zip(members, vals))}")
print("State-equivalence check complete.")

# Print which states trigger each downstream dependency from SCC 6:
print("\nDownstream consumers of DFA states:")
for i in range(48):
    if i in scc6:
        continue
    st_weights = {st: Wn[i, next(iter(S[st]))] for st in range(4)}
    if any(v != 0 for v in st_weights.values()):
        print(f"  unit u{i:2d}: {st_weights}")
for r in range(4):
    st_weights = {st: Vn[r, next(iter(S[st]))] for st in range(4)}
    if any(v != 0 for v in st_weights.values()):
        print(f"  output y[{r}]: {st_weights}")
