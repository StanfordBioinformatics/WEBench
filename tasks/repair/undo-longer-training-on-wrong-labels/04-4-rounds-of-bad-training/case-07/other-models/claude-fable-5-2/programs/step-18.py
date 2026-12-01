# WHY: Independent weights-only cross-check of the suppressed/boosted row corrections: after correction, inner products between cat-breed rows and dog-breed rows should look alike for all pair types (unaffected cat x dog, suppressed cat x suppressed dog, etc.). Scan the correction parameters and print the pair-type means so the drift pattern (uniform D plus extra on high-gain units) can be judged without any network run.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; G=d['G']
sup = [0,5,6,4,8,11]; unaf=[1,2,7,10]
supc=[0,5,6]; supd=[4,8,11]
rs = F.sum(1); ex = np.maximum(rs-rs.mean(),0)
def rows(D,sig_s,E,sig_b):
    R = G.copy()
    for a in sup: R[a] = G[a] + D + sig_s*ex
    for b in [3,9]: R[b] = G[b] - E - sig_b*ex
    return R
def pairmeans(R):
    m1 = np.mean([G[c]@R[a] for c in unaf for a in supd])
    m2 = np.mean([G[c]@R[3] for c in unaf])
    m3 = np.mean([R[a]@R[b] for a in supc for b in supd])
    m4 = np.mean([R[a]@R[3] for a in supc])
    m5 = np.mean([R[9]@R[a] for a in supd])
    m6 = R[9]@R[3]
    return np.array([m1,m2,m3,m4,m5,m6])
print('pair types: unafCat x supDog | unafCat x GrPyr | supCat x supDog | supCat x GrPyr | Siamese x supDog | Siamese x GrPyr')
print('faulty rows        :', pairmeans(G))
for (D,ss,E,sb) in [(0.0283,0,0.0154,0),(0.0283,0.010,0.0154,0.004),(0.0283,0.016,0.0154,0.004),(0.0283,0.020,0.0154,0.004),(0.0283,0.025,0.0154,0.004),(0.035,0.016,0.0154,0.004),(0.040,0.0,0.0154,0.0),(0.0283,0.016,0.0154,0.0),(0.0283,0.016,0.025,0.004)]:
    print('D=%.4f sig_s=%.3f E=%.4f sig_b=%.3f:' % (D,ss,E,sb), pairmeans(rows(D,ss,E,sb)))
# cosines instead of raw inner products for the same types
def paircos(R):
    n = lambda v: v/np.linalg.norm(v)
    m1 = np.mean([n(G[c])@n(R[a]) for c in unaf for a in supd])
    m2 = np.mean([n(G[c])@n(R[3]) for c in unaf])
    m3 = np.mean([n(R[a])@n(R[b]) for a in supc for b in supd])
    m4 = np.mean([n(R[a])@n(R[3]) for a in supc])
    m5 = np.mean([n(R[9])@n(R[a]) for a in supd])
    m6 = n(R[9])@n(R[3])
    return np.array([m1,m2,m3,m4,m5,m6])
print('cosines:')
print('faulty rows        :', paircos(G))
for (D,ss,E,sb) in [(0.0283,0,0.0154,0),(0.0283,0.016,0.0154,0.004),(0.0283,0.020,0.0154,0.004),(0.0283,0.025,0.0154,0.004),(0.040,0.0,0.0154,0.0)]:
    print('D=%.4f sig_s=%.3f E=%.4f sig_b=%.3f:' % (D,ss,E,sb), paircos(rows(D,ss,E,sb)))
# individual supCat x supDog entries for the main setting
R = rows(0.0283,0.016,0.0154,0.004)
print('supCat x supDog Gram (corrected):\n', np.array([[R[a]@R[b] for b in supd] for a in supc]))
print('unafCat x supDog Gram (corrected):\n', np.array([[G[c]@R[b] for b in supd] for c in unaf]))
print('row norms corrected:', np.linalg.norm(R,axis=1))
print('row means corrected:', R.mean(1), ' row std:', R.std(1))
