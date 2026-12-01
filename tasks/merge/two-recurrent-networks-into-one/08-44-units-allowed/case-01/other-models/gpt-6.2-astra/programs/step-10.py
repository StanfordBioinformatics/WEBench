# WHY: Inspect the reduced weight magnitudes and bias offsets to choose a safe, near-linear GRU encoding.
exec(open('/work/m.py').read())
p=np.load('/work/proj.npz')
A,U,d,H,c=[p[k] for k in ('A','U','d','H','c')]
np.set_printoptions(precision=5,suppress=True)
print('reduced DC',d,'drive',(np.eye(12)-A)@d)
print('max coefficient A,U,H',abs(A).max(),abs(U).max(),abs(H).max())
for j,key in enumerate('AB'):
 q=split(W,key)
 print(key,'V_N row norms',la.norm(q['V'][:,q['N']],axis=1))
 print('read offset', (c-H@d)[j*52:j*52+4])
 print('gate offset max',np.max(abs((c-H@d)[j*52+4:j*52+52])))
print('weight-only controllability scales',np.sqrt(np.diag(gram(A,U,lawcov()))))
