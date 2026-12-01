# WHY: Write the stated analytic, rank-three gated edit using summary geometry and a weight-only output-direction synthesis.
import numpy as np, hashlib
s=np.load('/work/design_stats.npz')
q=s['q']; scale=float(s['feature_sum'])
rows=s['rows'].astype(int); alpha=s['alpha']
assert np.all(alpha>0)
gain=64.0
U=np.zeros((128,8),dtype=np.float64)
V=np.zeros((8,129),dtype=np.float64)
for k,(j,a) in enumerate(zip(rows,alpha)):
    U[j,k]=1.0
    V[k,:128]=a*(gain/scale)*q-W['fc1_w'][j]
    V[k,128]=-W['fc1_b'][j]
np.savez('/work/answer.npz',U=U,V=V)
print("nonzero edited rows",rows)
print("rank",np.linalg.matrix_rank(U@V))
print("maximum entry magnitude",max(np.abs(U).max(),np.abs(V).max()))
print("sha256",hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
print("Mechanism: output-1-only relative lift = 64 * relu(q dot g) / target mean feature sum, apart from removal of the three original row contributions.")
