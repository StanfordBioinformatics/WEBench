# WHY: Construct the final rank-12 factors from the weight-only Gram repair and robust output-weight calibration.
import numpy as np, json
D=np.load('/work/source_weights.npz')
E=np.load('/work/prior_gram_edits.npz')
A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']
N=[0,1,3,6]; S=[2,5,7,9,10,11]; T=[4,8]

# Average the raw/normalized-trunk anchors and linear/Adam-normalized fault directions.
delta_A=sum(E[f'{typ}_{anchor}_6']
            for typ in ['linear','adam'] for anchor in ['raw','norm'])/4
# Bias reversal uses the same average signed update, without adding another rank.
delta_a=delta_A.mean(axis=1)
delta_1=np.column_stack([delta_A,delta_a])
u,s,vt=np.linalg.svd(delta_1,full_matrices=False)
U1=u[:,:12]*np.sqrt(s[:12])
V1=np.sqrt(s[:12])[:,None]*vt[:12]

# Robust affine distribution matching between weight tensors only.
q=np.linspace(.1,.95,35)
reference=np.quantile(B[N],q)
head2=np.column_stack([B,b])
repaired2=head2.copy()
parameters={}
for name,idx in [('suppressed',S),('recipients',T)]:
    x=np.quantile(B[idx],q)
    scale,offset=np.linalg.lstsq(np.column_stack([x,np.ones(len(q))]),
                               reference,rcond=None)[0]
    repaired2[idx]=scale*head2[idx]+offset
    parameters[name]={'scale':float(scale),'offset':float(offset)}
U2=np.eye(12,dtype=np.float64)
V2=repaired2-head2
answer={k:np.asarray(v,dtype=np.float64) for k,v in
        [('U1',U1),('V1',V1),('U2',U2),('V2',V2)]}
np.savez('/work/answer.npz',**answer)
print('Output calibration:',parameters)
print('First-layer edit norm:',np.linalg.norm(U1@V1))
print('First-layer edit rank:',np.linalg.matrix_rank(U1@V1))
print('Factorization residual:',np.linalg.norm(U1@V1-delta_1))
print('Output edit rank:',np.linalg.matrix_rank(U2@V2))
print('Unaffected output-row change:',np.max(np.abs(V2[N])))
for k,v in answer.items():
    print(k,v.shape,str(v.dtype),'finite',bool(np.isfinite(v).all()),'max_abs',float(np.max(np.abs(v))))
assert all(np.isfinite(v).all() and np.max(np.abs(v))<=1e6 for v in answer.values())
with open('/work/repair_design.json','w') as f:
    json.dump({'first_layer':'rank-12 ensemble of regularized, nonnegative reverse-fault Gram corrections; penalty 6 toward common-mode prior',
               'output_calibration':parameters,
               'behavior_tests_run':False},f,indent=2)
