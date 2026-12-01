# WHY: Compute comprehensive stats for all candidates to select the best one
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
fc1_w = W['fc1_w'].copy()
fc1_b = W['fc1_b'].copy()

unaff_idx = [1, 2, 7, 10]
group1 = [0, 5, 6, 9]
group2 = [3, 4, 8, 11]
all_affected = group1 + group2
target_norm = np.mean([np.linalg.norm(fc2_w[i]) for i in unaff_idx])

def candidate_A():
    A = np.zeros((6, 12, 128)); b = np.zeros(6); row_idx=0
    for t, mis in [(9,[0,5,6]), (3,[4,8,11])]:
        rt=fc2_w[t]
        for i in mis:
            ri=fc2_w[i]; A[row_idx,i,:]=rt; A[row_idx,t,:]+=ri; b[row_idx]=-np.dot(rt,ri); row_idx+=1
    A_2d=A.reshape(6,-1); d_flat=A_2d.T @ np.linalg.solve(A_2d@A_2d.T, b); d=d_flat.reshape(12,128)
    new_W = fc2_w + d
    for i in all_affected:
        n=np.linalg.norm(new_W[i])
        if n>0: new_W[i]=new_W[i]/n*target_norm
    return new_W, fc2_b.copy()

def candidate_B():
    new_W, _ = candidate_A()
    new_b = fc2_b.copy()
    new_b[all_affected] = np.mean(fc2_b[unaff_idx])
    return new_W, new_b

def candidate_C():
    r9=fc2_w[9]; sum1=np.sum(fc2_w[[0,5,6]], axis=0); h9=4*r9 - sum1
    r3=fc2_w[3]; sum2=np.sum(fc2_w[[4,8,11]], axis=0); h3=4*r3 - sum2
    new_W = fc2_w.copy()
    new_W[9]=h9; new_W[3]=h3
    for i in [0,5,6]:
        proj = np.dot(new_W[i], h9)/(np.dot(h9,h9)+1e-10)*h9
        new_W[i] = new_W[i] - 0.8*proj
    for i in [4,8,11]:
        proj = np.dot(new_W[i], h3)/(np.dot(h3,h3)+1e-10)*h3
        new_W[i] = new_W[i] - 0.8*proj
    for i in all_affected:
        n=np.linalg.norm(new_W[i])
        if n>0: new_W[i]=new_W[i]/n*target_norm
    return new_W, fc2_b.copy()

def candidate_D():
    rows1 = fc2_w[group1]; mean1=np.mean(rows1,axis=0); c1=rows1-mean1
    U1,s1,Vt1=np.linalg.svd(c1, full_matrices=False)
    rows2 = fc2_w[group2]; mean2=np.mean(rows2,axis=0); c2=rows2-mean2
    U2,s2,Vt2=np.linalg.svd(c2, full_matrices=False)
    Uu=fc2_w[unaff_idx]; mu=np.mean(Uu,axis=0); cu=Uu-mu
    _,st,_ = np.linalg.svd(cu, full_matrices=False)
    ns1=np.zeros_like(s1); k=min(len(s1),len(st)); ns1[:k]=st[:k]
    nc1=U1@np.diag(ns1)@Vt1; new1=nc1+mean1
    ns2=np.zeros_like(s2); ns2[:k]=st[:k]
    nc2=U2@np.diag(ns2)@Vt2; new2=nc2+mean2
    new_W=fc2_w.copy(); new_W[group1]=new1; new_W[group2]=new2
    for i in all_affected:
        n=np.linalg.norm(new_W[i])
        if n>0: new_W[i]=new_W[i]/n*target_norm
    return new_W, fc2_b.copy()

def candidate_E():
    a1,b1 = -0.2,0.1; a2,b2 = 2.0,1.55
    r1=fc2_w[group1].copy(); m1=np.mean(r1,axis=0)
    for il in [0,1,2]:
        d=r1[il]-m1; r1[il]=r1[il]-a1*d
    d=r1[3]-m1; r1[3]=r1[3]+b1*d
    for i in range(4):
        n=np.linalg.norm(r1[i])
        if n>0: r1[i]=r1[i]/n*target_norm
    r2=fc2_w[group2].copy(); m2=np.mean(r2,axis=0)
    for il in [1,2,3]:
        d=r2[il]-m2; r2[il]=r2[il]-a2*d
    d=r2[0]-m2; r2[0]=r2[0]+b2*d
    for i in range(4):
        n=np.linalg.norm(r2[i])
        if n>0: r2[i]=r2[i]/n*target_norm
    new_W=fc2_w.copy(); new_W[group1]=r1; new_W[group2]=r2
    return new_W, fc2_b.copy()

def stats(name, W, b):
    norms = [np.linalg.norm(W[i]) for i in range(12)]
    # avg abs dot within groups
    def avg_abs_dot(group):
        dots=[]
        for i in range(len(group)):
            for j in range(i+1,len(group)):
                dots.append(abs(np.dot(W[group[i]], W[group[j]])))
        return np.mean(dots)
    a1=avg_abs_dot(group1); a2=avg_abs_dot(group2); au=avg_abs_dot(unaff_idx)
    # bias range
    b_range = max(b) - min(b)
    # zero-input logits
    h0 = np.maximum(0, fc1_b)
    logits = W @ h0 + b
    print(f"{name:20s}: norms mean={np.mean(norms):.3f} (aff={np.mean([norms[i] for i in all_affected]):.3f}), avg_abs_dot g1={a1:.3f} g2={a2:.3f} unaff={au:.3f}, bias range={b_range:.3f}, zero_logit_range={max(logits)-min(logits):.3f}")
    # Also check pairwise dot products for target-mis specifically
    dot_tm1 = [np.dot(W[9], W[i]) for i in [0,5,6]]
    dot_tm2 = [np.dot(W[3], W[i]) for i in [4,8,11]]
    print(f"  target-mis dots g1: {[f'{x:.3f}' for x in dot_tm1]}, g2: {[f'{x:.3f}' for x in dot_tm2]}")

# Compute and print stats
print("=== Statistics ===")
print(f"Target norm: {target_norm:.4f}")
stats("Source", fc2_w, fc2_b)
stats("Candidate A", *candidate_A())
stats("Candidate B", *candidate_B())
stats("Candidate C", *candidate_C())
stats("Candidate D", *candidate_D())
stats("Candidate E", *candidate_E())
