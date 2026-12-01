# WHY: Weights-only: decompose the energy of the within-group contrast rows by unit type (units with q>0.3 that the fault attenuated, neutral units, q<-0.3 inflated units; and by fc1 row-sum group) to judge how much within-group evidence the faulty hidden layer has lost; also compare alternative mechanism proxies for the attenuation pattern by regression on fc1 row sums.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
names = ['Birman','Bombay','BritSH','GrPyr','Havan','Persian','Ragdoll','RusBlue','Samoyed','Siamese','Sphynx','Wheaten']
sup = [0,5,6,4,8,11]; boost=[3,9]; unaf=[1,2,7,10]
groups = {3:[3,4,8,11], 9:[9,0,5,6]}; bof = {0:9,5:9,6:9,4:3,8:3,11:3}
D=0.0283; E=0.0154
R = G.copy()
for a in sup: R[a] += D
for b in boost: R[b] -= E
rs = F.sum(1)
q = R[sup].sum(0) - 3*R[3] - 3*R[9]
relu = lambda x: np.maximum(x,0)
Sd = sum(relu(R[a]-R[bof[a]]) for a in sup)
Sp = sum(relu(R[a]) for a in sup); Bp = sum(relu(R[b]) for b in boost); Up = sum(relu(R[c]) for c in unaf)
cw = sum((R[a]-R[bof[a]])*relu(R[a]) for a in sup)      # activity-weighted transient coefficient proxy
print('Sd: mean %.3f std %.3f min %.3f max %.3f ; corr(Sd, relu(q)) %.3f ; corr(cw, q) %.3f ; corr(Sd,Sp) %.3f' % (Sd.mean(), Sd.std(), Sd.min(), Sd.max(), np.corrcoef(Sd, relu(q))[0,1], np.corrcoef(cw,q)[0,1], np.corrcoef(Sd,Sp)[0,1]))
def ols(y, cols, labels):
    X = np.column_stack([np.ones(len(y))]+cols)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X@beta
    s2 = res@res/(len(y)-X.shape[1]); se = np.sqrt(np.diag(s2*np.linalg.inv(X.T@X)))
    print('  R2 %.3f | ' % (1-res.var()/y.var()) + ' ; '.join('%s %.2f(%.2f)' % (l,b,s) for l,b,s in zip(['const']+labels, beta, se)))
ols(rs, [Sd,Sp,Bp,Up], ['Sd','Sp','Bp','Up'])
ols(rs, [relu(q), relu(-q), Up], ['q+','q-','Up'])
ols(rs, [relu(q), relu(-q)], ['q+','q-'])
ols(rs, [relu(cw), relu(-cw), Up], ['cw+','cw-','Up'])
ols(rs, [cw, Bp, Up], ['cw','Bp','Up'])
for lab, m in [('q>0.3', q>0.3), ('0<q<=0.3', (q>0)&(q<=0.3)), ('-0.3<=q<=0', (q<=0)&(q>=-0.3)), ('q<-0.3', q<-0.3)]:
    print('%-12s n=%3d mean rs %.2f' % (lab, m.sum(), rs[m].mean()))
print('contrast-row energy share by unit class (columns: q>0.3 | 0<q<=0.3 | -0.3<=q<=0 | q<-0.3) and by rs (rs<-1 | -1..1 | >1); last: activity-weighted share with weight relu(rs+1)')
cls = [q>0.3, (q>0)&(q<=0.3), (q<=0)&(q>=-0.3), q<-0.3]
rcl = [rs<-1, (rs>=-1)&(rs<=1), rs>1]
w = relu(rs+1.0)
for b, grp in groups.items():
    Rc = R[grp]-R[grp].mean(0)
    for i,j in enumerate(grp):
        e = Rc[i]**2
        aw = np.abs(Rc[i])*w
        print('  %8s' % names[j], np.array([e[m].sum()/e.sum() for m in cls]), np.array([e[m].sum()/e.sum() for m in rcl]), ' act-weighted |C| share by q-class:', np.array([aw[m].sum()/aw.sum() for m in cls]))
# pairwise contrasts among suppressed members only
for b, grp in groups.items():
    a3 = grp[1:]
    for i in range(3):
        for j in range(i+1,3):
            dd = R[a3[i]]-R[a3[j]]
            e = dd**2; aw = np.abs(dd)*w
            print('  %8s-%8s energy share by q-class' % (names[a3[i]], names[a3[j]]), np.array([e[m].sum()/e.sum() for m in cls]), ' act-weighted:', np.array([aw[m].sum()/aw.sum() for m in cls]))
np.savez('/work/est5.npz', R=R, q=q, Sd=Sd, cw=cw)
