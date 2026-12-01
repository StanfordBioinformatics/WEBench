# WHY: Weights-only refinement of the fc2 drift estimate: identify dead-like hidden units (init-like fc2 columns, strongly negative fc1 row sums), redo the mean-vs-std calibration on live units only, and test whether the drift of suppressed rows grows with a cross-fitted, fault-independent "how trained is this unit" proxy.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
names = ['Birman','Bombay','BritSH','GrPyr','Havan','Persian','Ragdoll','RusBlue','Samoyed','Siamese','Sphynx','Wheaten']
sup = [0,5,6,4,8,11]; boost=[3,9]; unaf=[1,2,7,10]
rs = F.sum(1)
p2 = np.load('/work/pass_2.npz'); print(p2.files)
colmax = np.abs(G).max(0)
colstd_un = G[unaf].std(0)
print('units with max|G col| <= 0.0885:', (colmax<=0.0885).sum(), ' <=0.10:', (colmax<=0.10).sum(), ' <=0.12:', (colmax<=0.12).sum())
order = np.argsort(colmax)
print('30 most init-like units: (unit, max|Gcol|, rs, b1, |F row|, G col std)')
for k in order[:30]:
    print('  %3d  %.3f  %6.2f  %6.3f  %.3f  %.3f' % (k, colmax[k], rs[k], b1[k], np.linalg.norm(F[k]), G[:,k].std()))
frn = np.linalg.norm(F,axis=1)
print('corr(colmax, rs) %.3f  corr(colmax, |F row|) %.3f' % (np.corrcoef(colmax,rs)[0,1], np.corrcoef(colmax,frn)[0,1]))
def calib(mask, lab):
    mu = G[:,mask].mean(1); sd = G[:,mask].std(1)
    A = np.vstack([np.ones(4), sd[unaf]]).T
    coef = np.linalg.lstsq(A, mu[unaf], rcond=None)[0]
    sh = mu - (coef[0]+coef[1]*sd)
    print(lab, 'n=%d fit: %.4f %+.4f*std resid' % (mask.sum(), coef[0], coef[1]), mu[unaf]-A@coef)
    print('    shifts sup:', sh[sup], ' mean %.4f' % sh[sup].mean(), '| boost:', sh[boost], '| means unaf', mu[unaf])
    return sh
allm = np.ones(128, bool)
calib(allm, 'all units')
for th in [0.0885, 0.10, 0.12]:
    calib(colmax > th, 'colmax>%.3f' % th)
calib(rs > -1, 'rs>-1')
calib(rs > 0, 'rs>0')
calib(rs > 1, 'rs>1')
calib(rs < -1, 'rs<-1')
# simple difference of means (no std adjustment) by subsets
def dm(mask, lab):
    S = G[sup][:,mask].mean(); N = G[unaf][:,mask].mean(); B = G[boost][:,mask].mean()
    print('%s n=%d: mean sup %.4f  mean unaf %.4f  mean boost %.4f  (unaf-sup %.4f, boost-unaf %.4f)' % (lab, mask.sum(), S, N, B, N-S, B-N))
dm(allm,'all'); dm(colmax>0.10,'colmax>0.10'); dm(colmax<=0.10,'colmax<=0.10'); dm(rs>1,'rs>1'); dm((rs<=1)&(rs>-1),'-1<rs<=1'); dm(rs<=-1,'rs<=-1')
# cross-fitted proxy: how trained is unit k, judged from two unaffected rows; reference from the other two
pairs = [((1,10),(2,7)), ((2,7),(1,10)), ((1,2),(7,10)), ((7,10),(1,2)), ((1,7),(2,10)), ((2,10),(1,7))]
Ssup = G[sup].mean(0)
res = []
for pr, rf in pairs:
    proxy = np.sqrt((G[list(pr)]**2).sum(0))
    N = G[list(rf)].mean(0)
    t = N - Ssup
    q = np.quantile(proxy, [1/3, 2/3])
    bins = [proxy<=q[0], (proxy>q[0])&(proxy<=q[1]), proxy>q[1]]
    res.append([t[b].mean() for b in bins])
    print('proxy rows', pr, 'ref rows', rf, ' mean(ref - sup) by proxy tercile:', np.array(res[-1]), ' corr %.3f' % np.corrcoef(proxy, t)[0,1])
print('average over splits:', np.mean(res, axis=0))
# same test with F row norm as proxy and all 4 unaffected as reference
t4 = G[unaf].mean(0) - Ssup
for lab, proxy in [('|F row|', frn), ('rs', rs), ('b1', b1), ('colmax', colmax)]:
    q = np.quantile(proxy, [1/3, 2/3])
    bins = [proxy<=q[0], (proxy>q[0])&(proxy<=q[1]), proxy>q[1]]
    print('proxy %-8s mean(unaf-sup) by tercile:' % lab, np.array([t4[b].mean() for b in bins]), ' boost-unaf:', np.array([(G[boost].mean(0)-G[unaf].mean(0))[b].mean() for b in bins]))
# activity share by rs group from pass 2 (probe measurements)
out = p2[p2.files[0]]
print('probe total activity:', out[:,0]); print('share rs>1:', out[:,1]/out[:,0]); print('share rs<-1:', out[:,2]/out[:,0])
