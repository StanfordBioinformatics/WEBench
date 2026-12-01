# WHY: Build (a) candidate P0: rank-1 in-place fc1 restoration kappa * Pperp(q) * 1^T/128 with the original fc2, to measure through EXECUTE its side effects on the six trained logits and its effect on suppressed logits; (b) candidate M_dead reading the activations of 12 presumed-dead hidden units (needed as free slots). Also print weights-only quantities for the calibration terms.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
names = ['Birman','Bombay','BritSH','GrPyr','Havan','Persian','Ragdoll','RusBlue','Samoyed','Siamese','Sphynx','Wheaten']
sup = [0,5,6,4,8,11]; boost=[3,9]; unaf=[1,2,7,10]; trained = [1,2,7,10,3,9]
D = 0.0283; E = 0.0154; kappa = 2.9
R = G.copy()
for a in sup: R[a] += D
for b in boost: R[b] -= E
q = R[sup].sum(0) - 3*R[3] - 3*R[9]
T = G[trained]                       # six trained rows (faulty, as used at test time)
Pq = T.T @ np.linalg.solve(T@T.T, T@q)
qperp = q - Pq
print('|q| %.3f  |Pq| %.3f  |qperp| %.3f ; mean q %.4f mean qperp %.4f ; std q %.3f std qperp %.3f' % (np.linalg.norm(q), np.linalg.norm(Pq), np.linalg.norm(qperp), q.mean(), qperp.mean(), q.std(), qperp.std()))
print('coefficients of Pq on trained rows (Bombay,BritSH,RusBlue,Sphynx,GrPyr,Siamese):', np.linalg.solve(T@T.T, T@q))
print('first-order sensitivities to qperp:  G rows . qperp =', G@qperp)
print('                                    R rows . qperp =', R@qperp)
print('R rows . Pq =', R@Pq)
print('R rows . q  =', R@q)
slots = [33, 57, 53, 65, 32, 125, 71, 89, 88, 20, 0, 41]
rs = F.sum(1)
print('slot units rs:', rs[slots], ' qperp on slots:', qperp[slots])
ell = kappa*qperp.copy()
print('ell = kappa*qperp: min %.2f max %.2f ; #>0.5: %d  #<-0.5: %d ; implied pre shift at gamma=115: std %.2f' % (ell.min(), ell.max(), (ell>0.5).sum(), (ell<-0.5).sum(), ell.std()*115/128))
# candidate P0
U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
U1[:,0] = ell; V1[0,:] = 1.0/128
np.savez('/work/P0.npz', U1=U1, V1=V1, U2=np.eye(12), V2=np.zeros((12,129)))
# candidate M_dead
fc2aug = np.hstack([G, b2[:,None]])
new = np.zeros((12,129))
for m,k in enumerate(slots): new[m,k] = 1.0
np.savez('/work/M_dead.npz', U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=new-fc2aug)
np.savez('/work/est3.npz', R=R, q=q, Pq=Pq, qperp=qperp, slots=np.array(slots))
# within-group centred contrast rows: Gram structure and calibration coefficients
for b,grp in [(3,[3,4,8,11]),(9,[9,0,5,6])]:
    Rg = R[grp]; Rc = Rg - Rg.mean(0)
    print('group', [names[j] for j in grp])
    print('   centred Gram:\n', Rc@Rc.T)
    print('   Rc . ones (drift calibration per unit of sum h, before D,E):', (G[grp]-G[grp].mean(0)).sum(1), ' after:', Rc.sum(1))
    print('   Rc . Pq:', Rc@Pq, '  Rc . q:', Rc@q, '  Rc . qperp:', Rc@qperp)
    print('   gamma-calibration (nats at gamma=115, m=0.5, kappa=2.9) for remainder Pq:', kappa*0.5*(Rc@Pq)*115/128, ' ; for full q:', kappa*0.5*(Rc@q)*115/128)
