# WHY: Search initialization seeds using differences of constant-background weights, a weight-only fingerprint.
import numpy as np, time
a=np.load('/work/source_weights.npz'); A=a['W1']; b=a['b1']
# PyTorch CPU float uniform uses the low 24 bits of MT19937 output.
def init(seed,n=9420):
    z=np.random.RandomState(seed).randint(0,2**32,size=n,dtype=np.uint32)
    return ((z & np.uint32(0xffffff)).astype(np.float64)/2**24*2-1)/28
t=time.time()
best=[]
targets=A[:4,0]-A[:4,27]
for seed in range(20000):
    v=init(seed,3*784+28)
    dif=v[np.arange(4)*784]-v[np.arange(4)*784+27]
    err=np.abs(dif-targets)
    if err.min()<2e-6:
        q=init(seed)
        D=q[:9408].reshape(12,784)
        c=q[9408:]
        E=np.abs((A[:,0]+b)-(D[:,0]+c))
        F=np.abs((A[:,0]-A[:,27])-(D[:,0]-D[:,27]))
        best.append((seed,int((E<2e-5).sum()),int((F<2e-5).sum()),E,F))
print('elapsed',time.time()-t,'candidates',len(best))
best.sort(key=lambda t:-(t[1]+t[2]))
for r in best[:20]:
    print('seed',r[0],'matches',r[1:3],'\nbias-corner errors',r[3],'\ncorner difference errors',r[4])
if best:
    np.savez('/work/seed_search.npz',seeds=np.array([r[0] for r in best]),matches=np.array([r[1:3] for r in best]))
