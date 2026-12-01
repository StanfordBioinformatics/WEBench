# WHY: Construct the final low-rank repair from the measured weight distributions and corruption-aligned weight statistics.
import numpy as np
from scipy.optimize import least_squares, brentq
import json, hashlib

D=np.load('/work/source_weights.npz')
A=D['fc1_w']; B=D['fc2_w']
sources=np.array([1,2,5,6,7,10])
receivers=np.array([0,11])
unaffected=np.array([3,4,8,9])
ps=np.array([.02,.05,.1,.15,.2,.25,.3,.4,.5,.6,.7,.75,.8,.85,.9,.95,.98])
use=(ps>=.1)&(ps<=.9)
reference=np.quantile(B[unaffected],ps)

# Reverse the monotone, bounded distribution shifts measured in the output rows.
BH=B.copy()
distribution_coefficients={}
for ids,name,lo,hi,initial in [
    (sources,'removed_labels',0.,.049,[.02,.15]),
    (receivers,'receiving_labels',-.049,0.,[-.027,.15])
]:
    q=np.quantile(B[ids],ps)
    fit=least_squares(
        lambda z:(q+np.clip(z[0]+z[1]*q,lo,hi)-reference)[use],
        initial
    )
    BH[ids]+=np.clip(fit.x[0]+fit.x[1]*B[ids],lo,hi)
    distribution_coefficients[name]=fit.x.tolist()

# Conservatively remove half the excess receiver/source alignment.
# Centering and norm preservation retain each receiver's calibrated mean and scale.
unmix_coefficients={}
for receiver,src in [(0,[5,7,10]),(11,[1,2,6])]:
    C=BH-BH.mean(1,keepdims=True)
    norms=np.linalg.norm(C,axis=1)
    Q=C/norms[:,None]
    v=Q[src].mean(0)
    t=Q[receiver]
    reference_alignment=np.mean([
        Q[src[i]]@Q[src[j]] for i in range(3) for j in range(i)
    ])
    def alignment(k):
        z=t-k*v
        return z@v/np.linalg.norm(z)
    k=0.
    if alignment(0)>reference_alignment and alignment(2)<reference_alignment:
        k=.5*brentq(lambda k:alignment(k)-reference_alignment,0,2)
    z=t-k*v
    BH[receiver]=BH[receiver].mean()+norms[receiver]*z/np.linalg.norm(z)
    unmix_coefficients[str(receiver)]=float(k)

# Estimate the first-layer drift using midpoint outgoing-weight contrasts.
BM=.5*(B+BH)
dc=BM[0]-BM[[5,7,10]].mean(0)
dd=BM[11]-BM[[1,2,6]].mean(0)
incoming_norm=np.linalg.norm(A,axis=1)
outgoing_max=np.max(np.abs(B),axis=0)
gate=np.maximum(
    np.clip((incoming_norm-.60)/.09,0.,1.),
    np.clip((outgoing_max-.085)/.04,0.,1.)
)
strength=np.linalg.norm(BH-BH.mean(0),axis=0)
X=np.c_[np.ones(128),strength,gate*dc,gate*dd]
coeff=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
u=gate*(coeff[-2]*dc+coeff[-1]*dd)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-u
V1[0,:]=1.
U2=np.eye(12,dtype=np.float64)
V2=np.zeros((12,129),dtype=np.float64)
V2[:,:128]=BH-B
V2[sources,128]=.030
V2[receivers,128]=-.030

answer={'U1':U1,'V1':V1,'U2':U2,'V2':V2}
for key,value in answer.items():
    assert value.dtype==np.float64
    assert np.isfinite(value).all()
    assert np.max(np.abs(value))<=1e6
np.savez('/work/answer.npz',**answer)

report={
    'output_distribution_coefficients':distribution_coefficients,
    'half_strength_unmix_coefficients':unmix_coefficients,
    'first_layer_weight_regression_coefficients':coeff.tolist(),
    'first_layer_correction_min_mean_max':[float(u.min()),float(u.mean()),float(u.max())],
    'first_layer_edit_rank':int(np.linalg.matrix_rank(U1@V1)),
    'second_layer_edit_rank':int(np.linalg.matrix_rank(V2)),
    'network_executions':0,
    'accuracy_measured':False
}
with open('/work/repair_design.json','w') as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
print('Unchanged unaffected output rows:',
      np.array_equal(V2[unaffected],np.zeros((4,129))))
print('Total submitted entries:',sum(x.size for x in answer.values()))
print('SHA256:',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
