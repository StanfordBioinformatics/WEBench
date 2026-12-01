# WHY: Weights-only check of a possible "arms-race" distortion among unaffected classes: regress fc1 row sums on positive and negative vote parts for each unaffected class (plus pooled affected-class terms) to see whether units voting for/against British Shorthair had their common-mode gain shifted more than for the other unaffected classes.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
names = ['Birman','Bombay','BritSH','GrPyr','Havan','Persian','Ragdoll','RusBlue','Samoyed','Siamese','Sphynx','Wheaten']
sup = [0,5,6,4,8,11]; boost=[3,9]; unaf=[1,2,7,10]
rs = F.sum(1)
Rq = G.copy()
for a in sup: Rq[a] += 0.0283
for b in boost: Rq[b] -= 0.0154
q = Rq[sup].sum(0) - 3*Rq[3] - 3*Rq[9]
relu = lambda x: np.maximum(x,0)
dead = [33, 57, 53, 65, 32, 125, 71, 89, 88, 20, 0, 41]
live = np.ones(128,bool); live[dead] = False
def ols(y, cols, labels, mask=None):
    if mask is None: mask = np.ones(len(y),bool)
    X = np.column_stack([np.ones(mask.sum())]+[c[mask] for c in cols]); yy = y[mask]
    beta = np.linalg.lstsq(X, yy, rcond=None)[0]
    res = yy - X@beta
    s2 = res@res/(len(yy)-X.shape[1]); se = np.sqrt(np.diag(s2*np.linalg.inv(X.T@X)))
    print('  R2 %.3f n=%d | ' % (1-res.var()/yy.var(), len(yy)) + ' ; '.join('%s %.2f(%.2f)' % (l,b,s) for l,b,s in zip(['const']+labels, beta, se)))
    return beta
cols = [relu(q), relu(-q)]; labels = ['q+','q-']
for c in unaf:
    cols += [relu(G[c]), relu(-G[c])]; labels += [names[c]+'+', names[c]+'-']
print('all units:'); ols(rs, cols, labels)
print('live units only:'); ols(rs, cols, labels, live)
cols2 = [q] ; labels2 = ['q']
for c in unaf:
    cols2 += [G[c]]; labels2 += [names[c]]
print('linear, all units:'); ols(rs, cols2, labels2)
print('linear, live units:'); ols(rs, cols2, labels2, live)
print('row norms^2 of unaffected rows, positive part / negative part:', [(round((relu(G[c])**2).sum(),3), round((relu(-G[c])**2).sum(),3)) for c in unaf])
print('corr between unaffected rows and q:', [round(np.corrcoef(G[c], q)[0,1],3) for c in unaf])
