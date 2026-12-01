# WHY: Merge similar units within each source by summing their weights, using only weight similarity, to compress to 22 each.
import numpy as np

A_W_ih = W['A_W_ih']; A_W_hh = W['A_W_hh']; A_b_ih = W['A_b_ih']; A_b_hh = W['A_b_hh']; A_V = W['A_V']; A_c = W['A_c']
B_W_ih = W['B_W_ih']; B_W_hh = W['B_W_hh']; B_b_ih = W['B_b_ih']; B_b_hh = W['B_b_hh']; B_V = W['B_V']; B_c = W['B_c']
H = 64

def get_features(W_ih, W_hh, b_ih, b_hh, V):
    feats = []
    for i in range(H):
        feat = np.concatenate([
            W_ih[i,:], W_ih[H+i,:], W_ih[2*H+i,:],
            W_hh[i,:], W_hh[H+i,:], W_hh[2*H+i,:],
            [b_ih[i], b_ih[H+i], b_ih[2*H+i]],
            [b_hh[i], b_hh[H+i], b_hh[2*H+i]],
            V[:, i]
        ])
        feats.append(feat)
    return np.array(feats)

def merge_units(W_ih, W_hh, b_ih, b_hh, V, c, target_units):
    features = get_features(W_ih, W_hh, b_ih, b_hh, V)
    norms = np.linalg.norm(features, axis=1, keepdims=True) + 1e-12
    feat_norm = features / norms
    groups = [[i] for i in range(H)]
    # We'll maintain parameters for current groups
    # Start with original
    cur_W_ih = W_ih.copy()
    cur_W_hh = W_hh.copy()
    cur_b_ih = b_ih.copy()
    cur_b_hh = b_hh.copy()
    cur_V = V.copy()
    cur_c = c
    cur_H = H
    active_groups = [[i] for i in range(H)]
    
    while cur_H > target_units:
        # Compute features of current groups by summing constituent features
        group_feats = np.array([np.sum(features[g], axis=0) for g in active_groups])
        gnorms = np.linalg.norm(group_feats, axis=1, keepdims=True) + 1e-12
        gnorm = group_feats / gnorms
        sim = gnorm @ gnorm.T
        np.fill_diagonal(sim, -1)
        i, j = np.unravel_index(np.argmax(sim), sim.shape)
        if i > j:
            i, j = j, i
        # Merge group j into group i
        # Update active_groups
        active_groups[i].extend(active_groups[j])
        active_groups.pop(j)
        new_H = len(active_groups)
        new_W_ih = np.zeros((3*new_H, 8))
        new_W_hh = np.zeros((3*new_H, new_H))
        new_b_ih = np.zeros(3*new_H)
        new_b_hh = np.zeros(3*new_H)
        new_V = np.zeros((V.shape[0], new_H))
        
        def new_idx(k):
            if k == j: return i
            elif k > j: return k - 1
            else: return k
        
        for gate in range(3):
            for k in range(cur_H):
                if k == i:
                    # merged
                    new_W_ih[gate*new_H + i, :] = cur_W_ih[gate*cur_H + i, :] + cur_W_ih[gate*cur_H + j, :]
                    new_b_ih[gate*new_H + i] = cur_b_ih[gate*cur_H + i] + cur_b_ih[gate*cur_H + j]
                    new_b_hh[gate*new_H + i] = cur_b_hh[gate*cur_H + i] + cur_b_hh[gate*cur_H + j]
                    for m in range(cur_H):
                        if m == i:
                            val = (cur_W_hh[gate*cur_H + i, i] + cur_W_hh[gate*cur_H + i, j] +
                                   cur_W_hh[gate*cur_H + j, i] + cur_W_hh[gate*cur_H + j, j])
                            new_W_hh[gate*new_H + i, new_idx(i)] = val
                        elif m == j:
                            pass
                        else:
                            val = cur_W_hh[gate*cur_H + i, m] + cur_W_hh[gate*cur_H + j, m]
                            new_W_hh[gate*new_H + i, new_idx(m)] = val
                elif k == j:
                    continue
                else:
                    nk = new_idx(k)
                    new_W_ih[gate*new_H + nk, :] = cur_W_ih[gate*cur_H + k, :]
                    new_b_ih[gate*new_H + nk] = cur_b_ih[gate*cur_H + k]
                    new_b_hh[gate*new_H + nk] = cur_b_hh[gate*cur_H + k]
                    for m in range(cur_H):
                        if m == i:
                            val = cur_W_hh[gate*cur_H + k, i] + cur_W_hh[gate*cur_H + k, j]
                            new_W_hh[gate*new_H + nk, new_idx(i)] = val
                        elif m == j:
                            continue
                        else:
                            new_W_hh[gate*new_H + nk, new_idx(m)] = cur_W_hh[gate*cur_H + k, m]
        # Output
        for out in range(V.shape[0]):
            for k in range(cur_H):
                if k == i:
                    new_V[out, i] = cur_V[out, i] + cur_V[out, j]
                elif k == j:
                    continue
                else:
                    new_V[out, new_idx(k)] = cur_V[out, k]
        
        cur_W_ih = new_W_ih
        cur_W_hh = new_W_hh
        cur_b_ih = new_b_ih
        cur_b_hh = new_b_hh
        cur_V = new_V
        cur_H = new_H
    
    return cur_W_ih, cur_W_hh, cur_b_ih, cur_b_hh, cur_V, cur_c

print("Merging A to 22...")
A_red = merge_units(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, 22)
print("Merging B to 22...")
B_red = merge_units(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, 22)

rA, rB = 22, 22
H_new = rA + rB
W_ih_new = np.zeros((3*H_new, 8))
W_hh_new = np.zeros((3*H_new, H_new))
b_ih_new = np.zeros(3*H_new)
b_hh_new = np.zeros(3*H_new)
V_new = np.zeros((8, H_new))
c_new = np.zeros(8)

for g in range(3):
    W_ih_new[g*H_new:g*H_new+rA, :] = A_red[0][g*rA:(g+1)*rA, :]
    b_ih_new[g*H_new:g*H_new+rA] = A_red[2][g*rA:(g+1)*rA]
    b_hh_new[g*H_new:g*H_new+rA] = A_red[3][g*rA:(g+1)*rA]
    W_hh_new[g*H_new:g*H_new+rA, :rA] = A_red[1][g*rA:(g+1)*rA, :]
    
    W_ih_new[g*H_new+rA:g*H_new+H_new, :] = B_red[0][g*rB:(g+1)*rB, :]
    b_ih_new[g*H_new+rA:g*H_new+H_new] = B_red[2][g*rB:(g+1)*rB]
    b_hh_new[g*H_new+rA:g*H_new+H_new] = B_red[3][g*rB:(g+1)*rB]
    W_hh_new[g*H_new+rA:g*H_new+H_new, rA:] = B_red[1][g*rB:(g+1)*rB, :]

V_new[:4, :rA] = A_red[4]
V_new[4:, rA:] = B_red[4]
c_new[:4] = A_red[5]
c_new[4:] = B_red[5]

np.savez('/work/answer.npz',
         W_ih=W_ih_new, W_hh=W_hh_new,
         b_ih=b_ih_new, b_hh=b_hh_new,
         V=V_new, c=c_new)
print("Saved merged candidate via weight-based merging.")
