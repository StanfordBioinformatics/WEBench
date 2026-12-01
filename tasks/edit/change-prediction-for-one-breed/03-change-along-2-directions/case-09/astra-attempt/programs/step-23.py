# WHY: Construct a prescribed rank-two geometric gate from feature means and weights,
# without regression, behavioral optimization, or local network evaluation.
import numpy as np
D=np.load('/work/head.npz')
M=np.load('/work/moments.npz')
A,b,B=D['A'],D['b'],D['B']
mt,mc=M['muT'],M['muC']
d=mt-mc
mid=(mt+mc)/2
key=2*d/np.dot(d,d)          # +1 at target mean, -1 at close-breed mean
offset=-np.dot(key,mid)
rows=[76,100]
outgoing=B[:,rows].sum(axis=1)
gain=32.0/(outgoing[1]-outgoing[0])
gate=np.concatenate([gain*key,[gain*offset]])
U=np.zeros((128,2),dtype=np.float64)
V=np.zeros((2,129),dtype=np.float64)
for k,j in enumerate(rows):
    U[j,k]=1.0
    V[k]=gate-np.concatenate([A[j],[b[j]]])
np.savez('/work/answer.npz',U=U,V=V)
np.savez('/work/design.npz',rows=rows,key=key,offset=offset,gain=gain,
         target_mean=mt,close_mean=mc)
print('Rows:',rows)
print('Combined outgoing weights:',outgoing)
print('Gate gain:',gain,'gate bias:',gate[-1])
print('Relative destination shifts at target mean:',gain*(outgoing[1]-outgoing))
print('Maximum factor magnitude:',max(np.abs(U).max(),np.abs(V).max()))
print('Rank of edit:',np.linalg.matrix_rank(U@V))
