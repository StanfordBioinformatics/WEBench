# WHY: Build candidate P1: in-place rank-1 fc1 edit that only RAISES units with q>0 (units voting for suppressed over boosted classes) by kappa*relu(q)*sum(g)/128, original fc2 kept, so EXECUTE can measure its side effects on the six trained logits. Also print weights-only calibration coefficients for the positive/negative parts of q.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
e = np.load('/work/est3.npz'); R=e['R']; q=e['q']
names = ['Birman','Bombay','BritSH','GrPyr','Havan','Persian','Ragdoll','RusBlue','Samoyed','Siamese','Sphynx','Wheaten']
kappa = 2.9
qp = np.maximum(q,0); qn = np.minimum(q,0)
rs = F.sum(1)
print('q+: n>0 %d, n>0.3 %d, max %.2f, sum %.2f ; q-: n<0 %d, n<-0.3 %d, min %.2f, sum %.2f' % ((qp>0).sum(), (qp>0.3).sum(), qp.max(), qp.sum(), (qn<0).sum(), (qn<-0.3).sum(), qn.min(), qn.sum()))
print('mean rs of units with q>0.3: %.2f ; with q<-0.3: %.2f ; |q|<=0.3: %.2f' % (rs[q>0.3].mean(), rs[q<-0.3].mean(), rs[np.abs(q)<=0.3].mean()))
print('G rows . q+ :', G@qp)
print('G rows . q- :', G@qn)
print('R rows . q+ :', R@qp)
print('R rows . q- :', R@qn)
for b,grp in [(3,[3,4,8,11]),(9,[9,0,5,6])]:
    Rc = R[grp]-R[grp].mean(0)
    print('group', [names[j] for j in grp], ' Rc.q+ :', Rc@qp, ' Rc.q- :', Rc@qn, ' Rc.1 :', Rc.sum(1))
U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
U1[:,0] = kappa*qp; V1[0,:] = 1.0/128
np.savez('/work/P1.npz', U1=U1, V1=V1, U2=np.eye(12), V2=np.zeros((12,129)))
np.savez('/work/est4.npz', qp=qp, qn=qn)
print('P1 saved; implied pre-activation raise at gamma=115: max %.2f, mean over q>0 units %.2f' % (kappa*qp.max()*115/128, kappa*qp[qp>0].mean()*115/128))
