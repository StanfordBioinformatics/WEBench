# WHY: Construct one analytic rank-one template insertion from measured means/covariances, without a loss, regression targets, or behavioral search.
import numpy as np, json
S=np.load('/work/all_measured.npz')
G=S['G']; breeds=S['breeds']
P=G/G.sum(axis=-1,keepdims=True)

# Equal-breed background moments, with every supplied photograph and fixed view included.
mus=[]; seconds=[]
for b in range(15):
    X=P[:,breeds==b].reshape(-1,128)
    mus.append(X.mean(axis=0))
    seconds.append(X.T@X/len(X))
mu_background=np.mean(mus,axis=0)
second_background=np.mean(seconds,axis=0)
C=second_background-np.outer(mu_background,mu_background)
C=(C+C.T)/2
mu_target=P[:,breeds==15].mean(axis=(0,1))

# Fixed covariance preconditioner of the measured concept direction.
ridge=np.trace(C)/128
e,Q=np.linalg.eigh(C)
direction=mu_target-mu_background
q=Q@((Q.T@direction)/(np.maximum(e,0)+ridge))
q=q/np.dot(q,direction)
midpoint=np.dot(q,(mu_target+mu_background)/2)

# Because g is nonnegative, multiplying a feature-proportion gate by sum(g)
# is implemented exactly by a linear row, without adding a network layer.
gain=16.0
new_row=gain*(q-midpoint*np.ones(128))
new_bias=0.0
j=100
U=np.zeros((128,1),dtype=np.float64)
U[j,0]=1.0
V=np.empty((1,129),dtype=np.float64)
V[0,:128]=new_row-np.asarray(W['fc1_w'])[j]
V[0,128]=new_bias-np.asarray(W['fc1_b'])[j]
np.savez('/work/answer.npz',U=U,V=V)
np.savez('/work/design_stats.npz',q=q,midpoint=midpoint,ridge=ridge,
         target_mean=mu_target,background_mean=mu_background,covariance=C)
print('Fixed design: unit',j,'gain',gain,'ridge',ridge)
print('Max absolute U,V:',np.abs(U).max(),np.abs(V).max())
print('Changed rows:',np.flatnonzero(U[:,0]))
print('Output-weight column:',np.asarray(W['fc2_w'])[:,j])
print('Background mean and standard deviation along the normalized concept direction:',
      0.0, np.sqrt(q@C@q))
print('Target mean along the normalized concept direction:',q@direction)
with open('/work/design.json','w') as f:
    json.dump({'unit':j,'gain':gain,'ridge':float(ridge),
               'mechanism':'single-row replacement by a moment-preconditioned, midpoint-thresholded concept template',
               'post_test_tuning':False},f,indent=2)
