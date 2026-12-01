# WHY: Weights-only diagnostics of the predicted Adam-drift signatures: (1) fc2 row mean vs row std relation (unaffected rows as healthy reference) to estimate uniform drifts of suppressed/boosted rows; (2) fc1 row sums (common-mode input gain per hidden unit) - histogram and relation to fc2 rows / preferred class; (3) per-unit contrast between suppressed and unaffected fc2 entries.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
names = ['Birman','Bombay','BritSH','GrPyr','Havan','Persian','Ragdoll','RusBlue','Samoyed','Siamese','Sphynx','Wheaten']
sup = [0,5,6,4,8,11]; boost=[3,9]; unaf=[1,2,7,10]
grpA=[3,4,8,11]; grpB=[9,0,5,6]
mu = G.mean(1); sd = G.std(1)
A = np.vstack([np.ones(4), sd[unaf]]).T
coef = np.linalg.lstsq(A, mu[unaf], rcond=None)[0]
print('mean-vs-std fit on unaffected rows: mean = %.4f + %.4f*std ; residuals' % tuple(coef), mu[unaf]-A@coef)
for j in range(12):
    pred = coef[0]+coef[1]*sd[j]
    print('%8s mean %.4f std %.4f predicted-healthy-mean %.4f  shift %.4f   b2 %.3f' % (names[j], mu[j], sd[j], pred, mu[j]-pred, b2[j]))
# median-based too
med = np.median(G,axis=1)
print('row medians:', med)
# skewness of rows
sk = ((G-mu[:,None])**3).mean(1)/sd**3
print('row skewness:', sk)
# F row sums
rs = F.sum(1)
print('F row sums: mean %.3f std %.3f rms %.3f min %.3f max %.3f' % (rs.mean(), rs.std(), np.sqrt((rs**2).mean()), rs.min(), rs.max()))
h, edges = np.histogram(rs, bins=24)
for c,e0,e1 in zip(h, edges[:-1], edges[1:]):
    print('  [%6.2f,%6.2f) %s' % (e0,e1,'#'*c))
print('F col sums: mean %.3f std %.3f' % (F.sum(0).mean(), F.sum(0).std()))
h2, edges2 = np.histogram(F.sum(0), bins=16)
for c,e0,e1 in zip(h2, edges2[:-1], edges2[1:]):
    print('  [%6.2f,%6.2f) %s' % (e0,e1,'#'*c))
q = sum(G[a]-G[3] for a in [4,8,11]) + sum(G[a]-G[9] for a in [0,5,6])
print('corr(rowsum, q) = %.3f ; corr(rowsum, b1) = %.3f ; corr(b1, q) = %.3f' % (np.corrcoef(rs,q)[0,1], np.corrcoef(rs,b1)[0,1], np.corrcoef(b1,q)[0,1]))
Ssup = G[sup].mean(0); Nun = G[unaf].mean(0); Bb = G[boost].mean(0)
print('corr(rowsum, mean sup rows) %.3f ; corr(rowsum, mean unaf rows) %.3f ; corr(rowsum, mean boost rows) %.3f' % (np.corrcoef(rs,Ssup)[0,1], np.corrcoef(rs,Nun)[0,1], np.corrcoef(rs,Bb)[0,1]))
for j in range(12):
    print('%8s corr(G row, F rowsum) %.3f  corr(G row, b1) %.3f' % (names[j], np.corrcoef(G[j],rs)[0,1], np.corrcoef(G[j],b1)[0,1]))
# preferred class per unit
pref = G.argmax(0)
for j in range(12):
    idx = np.where(pref==j)[0]
    if len(idx):
        print('units preferring %8s: n=%2d  mean F rowsum %.3f  mean b1 %.3f  mean colsum(G) %.3f' % (names[j], len(idx), rs[idx].mean(), b1[idx].mean(), G[:,idx].sum(0).mean()))
# contrast suppressed vs unaffected per unit
t = Nun - Ssup
print('t = mean_unaf - mean_sup per unit: mean %.4f std %.4f' % (t.mean(), t.std()))
print('corr(t, rowsum) %.3f corr(t, b1) %.3f' % (np.corrcoef(t,rs)[0,1], np.corrcoef(t,b1)[0,1]))
# cross-group common factor
mc = G[[0,5,6]].mean(0); md = G[[4,8,11]].mean(0)
print('mc.md %.3f |mc|^2 %.3f |md|^2 %.3f corr(mc,md) %.3f ; corr(mc,Nun) %.3f corr(md,Nun) %.3f ; corr(mc, G3) %.3f corr(md,G9) %.3f' % (mc@md, mc@mc, md@md, np.corrcoef(mc,md)[0,1], np.corrcoef(mc,Nun)[0,1], np.corrcoef(md,Nun)[0,1], np.corrcoef(mc,G[3])[0,1], np.corrcoef(md,G[9])[0,1]))
# column sums of G
cs = G.sum(0)
print('G column sums: mean %.3f std %.3f ; corr(colsum, F rowsum) %.3f ; corr(colsum,b1) %.3f' % (cs.mean(), cs.std(), np.corrcoef(cs,rs)[0,1], np.corrcoef(cs,b1)[0,1]))
# sorted units by F row sum: show G columns pattern for extremes
order = np.argsort(rs)
print('most negative F rowsum units (rowsum, b1, G column):')
for k in order[:8]:
    print('  %6.2f %6.3f' % (rs[k], b1[k]), G[:,k])
print('most positive F rowsum units:')
for k in order[-8:]:
    print('  %6.2f %6.3f' % (rs[k], b1[k]), G[:,k])
