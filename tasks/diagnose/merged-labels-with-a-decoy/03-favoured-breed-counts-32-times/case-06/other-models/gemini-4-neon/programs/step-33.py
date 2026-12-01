# WHY: Test whether strict hero neurons in Groups A, B, C had their own positive fc1_w weights (top10/p95/norm) CRUSHED DOWN (MERGED) or BOOSTED UP (DECOY), compared directly against leader units and pro-L units.
import numpy as np
from scipy import stats

fc2_w = W["fc2_w"]   # (12, 128)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
leaders = {"A": 11, "B": 2, "C": 4}
sibs = {"A": [0, 1, 5], "B": [3, 7, 8], "C": [6, 9, 10]}

arg_raw = np.argmax(fc2_w, axis=0)

def summarize_rows(label, mask):
    sub = fc1_w[mask] # (m, 128)
    s_sorted = np.sort(sub, axis=1)
    top5  = s_sorted[:, -5:].mean(axis=1)
    top10 = s_sorted[:, -10:].mean(axis=1)
    top16 = s_sorted[:, -16:].mean(axis=1)
    p50   = np.median(sub, axis=1)
    bot16 = s_sorted[:, :16].mean(axis=1)
    bot10 = s_sorted[:, :10].mean(axis=1)
    rn    = np.linalg.norm(sub, axis=1)
    rm    = sub.mean(axis=1)
    rng   = top16 - bot16
    pos_n = np.linalg.norm(np.maximum(sub, 0), axis=1)
    neg_n = np.linalg.norm(np.minimum(sub, 0), axis=1)
    print(f"  {label:28s} (n={mask.sum():2d}) | mean={rm.mean():+.4f} top5={top5.mean():+.4f} top10={top10.mean():+.4f} p50={p50.mean():+.4f} bot10={bot10.mean():+.4f} | norm={rn.mean():.4f} |fc1+|={pos_n.mean():.4f} |fc1-|={neg_n.mean():.4f} rng={rng.mean():.4f} b={fc1_b[mask].mean():+.4f}")
    return top10, bot10, pos_n, neg_n, rm

print("=== fc1_w ROW DISTRIBUTION: STRICT HERO UNITS vs PRO-L SIB UNITS vs LEADER UNITS ===")
print("  MERGED predicts for HERO units: top5, top10, |fc1+| CRUSHED DOWN vs Leader units (and bot10 more negative!)")
print("  DECOY  predicts for HERO units: top5, top10, |fc1+| BOOSTED UP (at least >= Leader units, and rng WIDER!)")
for gname in ["A", "B", "C"]:
    L = leaders[gname]; S = sibs[gname]
    m_hero = np.isin(arg_raw, S) & (fc2_w[L] < 0.0)
    m_pro  = np.isin(arg_raw, S) & (fc2_w[L] >= 0.0)
    m_lead = (arg_raw == L)
    print(f"\n--- Group {gname} (L={L}, sibs={S}) ---")
    h_t10, h_b10, h_pn, h_nn, h_rm = summarize_rows("Strict HERO (arg in S, wL<0)", m_hero)
    p_t10, p_b10, p_pn, p_nn, p_rm = summarize_rows("Pro-L sib   (arg in S, wL>=0)", m_pro)
    l_t10, l_b10, l_pn, l_nn, l_rm = summarize_rows("Leader      (arg == L)       ", m_lead)
    # t-test: hero vs leader on top10, |fc1+|, and rm
    t_top, p_top = stats.ttest_ind(h_t10, l_t10)
    t_pn, p_pn = stats.ttest_ind(h_pn, l_pn)
    t_rm, p_rm = stats.ttest_ind(h_rm, l_rm)
    print(f"  >> HERO minus LEADER: d_top10={h_t10.mean()-l_t10.mean():+.4f} (t={t_top:+.2f}, p={p_top:.4f}) | d_|fc1+|={h_pn.mean()-l_pn.mean():+.4f} (t={t_pn:+.2f}, p={p_pn:.4f}) | d_rm={h_rm.mean()-l_rm.mean():+.4f} (t={t_rm:+.2f}, p={p_rm:.4f})")

# 2. ALSO check: across ALL 128 hidden units, compare fc1_w[u] on EACH hero unit's OWN trunk channels vs Leader's trunk channels!
# Define K_L = top-24 trunk channels of mean(fc1_w[m_lead], axis=0)
# Define K_H = top-24 trunk channels of mean(fc1_w[m_hero], axis=0) (or leave-one-unit-out so no selection bias!)
print("\n=== LEAVE-ONE-OUT TRUNK-CHANNEL TEST ON STRICT HERO UNITS vs LEADER UNITS ===")
print("For each hero unit u in group G, define K_other_hero = top-16 trunk channels of the OTHER hero units of G,")
print("and K_lead = top-16 trunk channels of the Leader units of G (and K_other_G = other 2 groups' leader trunk channels).")
for gname in ["A", "B", "C"]:
    L = leaders[gname]; S = sibs[gname]
    m_hero = np.isin(arg_raw, S) & (fc2_w[L] < 0.0)
    m_lead = (arg_raw == L)
    hero_idx = np.where(m_hero)[0]
    lead_idx = np.where(m_lead)[0]
    v_lead = fc1_w[lead_idx].mean(axis=0)
    K_lead = np.argsort(v_lead)[-16:]
    # For each hero unit u, check its mean weight on K_lead AND on K_other_hero (excluding u!)
    on_Klead_h, on_Khero_h = [], []
    for u in hero_idx:
        others = [x for x in hero_idx if x != u]
        K_oh = np.argsort(fc1_w[others].mean(axis=0))[-16:]
        on_Klead_h.append(fc1_w[u, K_lead].mean())
        on_Khero_h.append(fc1_w[u, K_oh].mean())
    # Same leave-one-out for leader units on K_other_lead and K_all_hero!
    K_all_hero = np.argsort(fc1_w[hero_idx].mean(axis=0))[-16:]
    on_Klead_l, on_Khero_l = [], []
    for u in lead_idx:
        others = [x for x in lead_idx if x != u]
        K_ol = np.argsort(fc1_w[others].mean(axis=0))[-16:]
        on_Klead_l.append(fc1_w[u, K_ol].mean())
        on_Khero_l.append(fc1_w[u, K_all_hero].mean())
    print(f"Group {gname} (L={L:2d}):")
    print(f"  HERO units on K_other_hero (own LOO) = {np.mean(on_Khero_h):+.4f} | on K_lead     = {np.mean(on_Klead_h):+.4f}")
    print(f"  LEAD units on K_other_lead (own LOO) = {np.mean(on_Klead_l):+.4f} | on K_all_hero = {np.mean(on_Khero_l):+.4f}")

# 3. Also check ALL 128 hidden units: histogram of fc1_rm split by (argmax in leaders {11,2,4}) vs (argmax in 9 siblings & own L<0) vs (argmax in 9 siblings & own L>=0)
m_all_L = np.isin(arg_raw, [11, 2, 4])
m_all_hero = np.zeros(128, dtype=bool)
m_all_pro = np.zeros(128, dtype=bool)
for gname in ["A", "B", "C"]:
    L = leaders[gname]; S = sibs[gname]
    m_all_hero |= (np.isin(arg_raw, S) & (fc2_w[L] < 0.0))
    m_all_pro  |= (np.isin(arg_raw, S) & (fc2_w[L] >= 0.0))
print("\n=== ALL 128 UNITS PARTITION CHECK ===")
print(f"  Leader argmax (n={m_all_L.sum()}):       fc1_rm mean={fc1_w[m_all_L].mean():+.5f}, frac<0={(fc1_w[m_all_L].mean(axis=1)<0).mean():.3f}")
print(f"  Pro-L sib argmax (n={m_all_pro.sum()}):  fc1_rm mean={fc1_w[m_all_pro].mean():+.5f}, frac<0={(fc1_w[m_all_pro].mean(axis=1)<0).mean():.3f}")
print(f"  Hero sib argmax (n={m_all_hero.sum()}):  fc1_rm mean={fc1_w[m_all_hero].mean():+.5f}, frac<0={(fc1_w[m_all_hero].mean(axis=1)<0).mean():.3f}")
