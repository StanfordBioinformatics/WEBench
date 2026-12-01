# WHY: Analyze joint controllability and observability using weight-derived Lyapunov equations; compare nonlinear-unit input rows across sources.
exec(open('/work/m.py').read())
from scipy.spatial.distance import cdist
np.set_printoptions(precision=5,suppress=False,linewidth=140)
a,b=[split(W,p) for p in 'AB']
F=la.block_diag(a['F'],b['F'])
G=np.row_stack((a['G'][:,:9],b['G'][:,:9]))
C=la.block_diag(a['C'],b['C'])
P=la.solve_discrete_lyapunov(F,G@G.T)
Q=la.solve_discrete_lyapunov(F.T,C.T@C)
s,U=la.eigh(P)
print('joint reachability factor sv',np.sqrt(s[::-1][:40].clip(0)))
for name,Ci in [('all',C),('V',la.block_diag(a['C'][:4],b['C'][:4]))]:
 Q=la.solve_discrete_lyapunov(F.T,Ci.T@Ci)
 qs,qu=la.eigh(Q)
 print(name,'joint Hankel sv',la.svdvals((np.sqrt(qs.clip(0))[:,None]*qu.T)@(U*np.sqrt(s.clip(0)))).round(8)[:40])
def feats(dic):
 I=dic['I'][:,dic['N']]
 bt=(dic['b']+dic['d'])[:,dic['N']]
 return np.concatenate([np.column_stack((ig,bb)) for ig,bb in zip(I[:2],bt[:2])],axis=1)
D=cdist(feats(a),feats(b))
print('nearest nonlinear units by input reset/update and biases',list(zip(D.argmin(axis=1),D.min(axis=1))))
# approximate compressed observability of driven linear directions
print('C on top 20 joint controllability directions, col norms',np.linalg.norm(C@U[:,-1:-21:-1],axis=0))
