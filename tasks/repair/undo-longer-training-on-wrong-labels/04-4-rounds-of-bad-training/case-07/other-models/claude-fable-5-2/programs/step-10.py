# WHY: Weights-only: pooled regressions of fc1 row sums on vote patterns (positive/negative parts, by class type) to choose the functional form/amplitude of the fc1 common-mode fault on units voting for suppressed classes; first-order sensitivities rho_j of each logit to the proposed restoration; energy terms needed for calibrating the boosted-row inflation.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
names = ['Birman','Bombay','BritSH','GrPyr','Havan','Persian','Ragdoll','RusBlue','Samoyed','Siamese','Sphynx','Wheaten']
sup = [0,5,6,4,8,11]; boost=[3,9]; unaf=[1,2,7,10]
bof = {0:9,5:9,6:9,4:3,8:3,11:3}
D = 0.0283; E = 0.0154
Gh = G.copy()
for a in sup: Gh[a] += D
for b in boost: Gh[b] -= E
rs = F.sum(1)
relu = lambda x: np.maximum(x,0)
def ols(y, cols, labels, show=True):
    X = np.column_stack([np.ones(len(y))]+cols)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X@beta
    s2 = res@res/(len(y)-X.shape[1]); se = np.sqrt(np.diag(s2*np.linalg.inv(X.T@X)))
    if show:
        print('  R2 %.3f resid sd %.3f | ' % (1-res.var()/y.var(), res.std()) + ' ; '.join('%s %.2f(%.2f)' % (l,b,s) for l,b,s in zip(['const']+labels, beta, se)))
    return beta, res
Sp = sum(relu(Gh[a]) for a in sup); Sn = sum(relu(-Gh[a]) for a in sup)
Bp = sum(relu(Gh[b]) for b in boost); Bn = sum(relu(-Gh[b]) for b in boost)
Up = sum(relu(Gh[c]) for c in unaf); Un = sum(relu(-Gh[c]) for c in unaf)
print('pooled regressors:')
ols(rs, [Sp,Sn,Bp,Bn,Up,Un], ['sup+','sup-','boost+','boost-','unaf+','unaf-'])
ols(rs, [Sp,Bp,Up], ['sup+','boost+','unaf+'])
ols(rs, [Sp,Sn,Bp,Bn], ['sup+','sup-','boost+','boost-'])
Sd = sum(relu(Gh[a]-Gh[bof[a]]) for a in sup)
Sl = sum(Gh[a] for a in sup); Bl = sum(Gh[b] for b in boost); Ul = sum(Gh[c] for c in unaf)
ols(rs, [Sd,Bp,Up], ['relu(sup-b)','boost+','unaf+'])
ols(rs, [Sl,Bl,Ul], ['sup lin','boost lin','unaf lin'])
Smax = np.max(Gh[sup],axis=0)
ols(rs, [relu(Smax),Bp,Up], ['relu(max sup)','boost+','unaf+'])
# per group pooled
SpA = sum(relu(Gh[a]) for a in [4,8,11]); SpB = sum(relu(Gh[a]) for a in [0,5,6])
ols(rs, [SpA,SpB,relu(Gh[3]),relu(Gh[9]),Up], ['supA+','supB+','GrPyr+','Siam+','unaf+'])
# binned means: units by max suppressed vote
for lo,hi in [(-1,0.0),(0.0,0.03),(0.03,0.06),(0.06,0.09),(0.09,0.2)]:
    m = (Smax>lo)&(Smax<=hi)
    print('  max sup vote in (%.2f,%.2f]: n=%3d mean rs %6.2f  mean Sp %.3f mean Bp %.3f mean Up %.3f' % (lo,hi,m.sum(), rs[m].mean() if m.sum() else np.nan, Sp[m].mean() if m.sum() else np.nan, Bp[m].mean() if m.sum() else np.nan, Up[m].mean() if m.sum() else np.nan))
# proposed restoration pattern (per unit row-sum correction) and first-order sensitivities
for coef in [15.0]:
    ell = coef*Sp
    print('restoration ell = %.0f * sum_a relu(vote_a): mean %.3f max %.3f ; n units with ell>0.5: %d' % (coef, ell.mean(), ell.max(), (ell>0.5).sum()))
    rho = G @ ell
    rho_h = Gh @ ell
    for j in range(12):
        print('   %8s rho (faulty row) %7.3f   rho (drift-corrected row) %7.3f' % (names[j], rho[j], rho_h[j]))
print('energy sum relu(Gh[b])^2:', [(relu(Gh[b])**2).sum() for b in boost], ' sum relu(Gh[a])^2:', [(relu(Gh[a])**2).sum() for a in sup])
print('Gh[b].relu(Gh[b]) with faulty row:', [G[b]@relu(Gh[b]) for b in boost])
# cross terms: contrast rows on the b-inflation pattern
for b,grp in [(3,[3,4,8,11]),(9,[9,0,5,6])]:
    infl = relu(Gh[b])
    R = Gh[grp]
    Rc = R - R.mean(0)
    print('group of', names[b], ': contrast rows . relu(Gh[b]) =', Rc@infl, ' ; contrast rows . ones =', Rc.sum(1), ' ; contrast rows . ell =', Rc@(15*Sp))
np.savez('/work/est2.npz', Gh=Gh, Sp=Sp, Bp=Bp, rs=rs)
