# WHY: FINAL_WEIGHT_REPAIR — assemble the selected weight-only reconstruction, measure held-out parameter errors, and preserve every unflagged parameter exactly.
import numpy as np,json
from scipy.fft import idct
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
SF=np.load('/work/expanded_spectral_features.npz')
PD=np.load('/work/path_kernel_data.npz');WK=np.load('/work/weighted_path_kernels.npz')
NL=np.load('/work/nonlinear_kernels.npz');BF=np.load('/work/bias_features.npz')
bnames=np.load('/work/bias_names.npy').tolist()
good=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10])
Y=PD['Y'];F=SF['F']
K=WK['kernels'][16]+PD['Ki']+.05*NL['STsquare']

def predict_dc(train,test):
    n=len(train)
    mat=np.block([[K[np.ix_(train,train)]+.01*np.eye(n),np.ones((n,1))],
                  [np.ones((1,n)),np.zeros((1,1))]])
    co=np.linalg.solve(mat,np.vstack([Y[train,:2],np.zeros((1,2))]))
    return np.column_stack([K[np.ix_(test,train)],np.ones(len(test))])@co

def predict_spectra(train,test):
    P=np.zeros((len(test),2,48))
    names=['identity','Tfull','M']
    for band in [list(range(1,8)),list(range(8,48))]:
        for c in range(2):
            X=np.stack([SF[n][train][:,c,band].ravel() for n in names],1)
            Xt=np.stack([SF[n][test][:,c,band].ravel() for n in names],1)
            y=F[train][:,c,band].ravel()
            scale=np.sqrt(np.mean(X**2,axis=0)+1e-8);X/=scale;Xt/=scale
            co=np.linalg.solve(X.T@X+.01*len(y)*np.eye(len(names)),X.T@y)
            P[:,c,band]=(Xt@co).reshape(len(test),len(band))
    return P

bcols=[bnames.index(n) for n in ['B_db2','B0_C0_db3','Bnorm']]
XB=np.column_stack([np.ones(12),BF['X'][:,bcols]])
def predict_bias(train,test):
    co=np.linalg.solve(XB[train].T@XB[train]+np.diag([0,.1,.1,.1]),
                       XB[train].T@S['b1'][train])
    return XB[test]@co

# Parameter-only holdouts: no inputs, outputs, labels, or hidden activations.
cv_dc=[];cv_ac=[];cv_b=[]
for j in good:
    train=good[good!=j];test=np.array([j])
    cv_dc.append(predict_dc(train,test)[0]-Y[j,:2])
    cv_ac.append(predict_spectra(train,test)[0,:,1:]-F[j,:,1:])
    cv_b.append(float(predict_bias(train,test)[0]-S['b1'][j]))
print('LOO mean-coefficient MSE',np.mean(np.array(cv_dc)**2))
print('LOO non-DC squared row error',np.mean(np.sum(np.array(cv_ac)**2,axis=(1,2))))
print('LOO bias MSE',np.mean(np.array(cv_b)**2))

P=predict_spectra(good,bad)
P[:,:,0]=predict_dc(good,bad)
A=S['W1'].copy();b=S['b1'].copy()
A[bad]=idct(P,norm='ortho',axis=2).reshape(3,96)
b[bad]=predict_bias(good,bad)
mask=np.zeros(12,dtype=np.float64);mask[bad]=1.
assert np.array_equal(A[good],S['W1'][good])
assert np.array_equal(b[good],S['b1'][good])
assert np.all(np.isfinite(A)) and np.all(np.isfinite(b))
np.savez('/work/answer.npz',corrupt_mask=mask,W1=A.astype(np.float64),b1=b.astype(np.float64))
print('final mask',mask)
print('flagged-row HR sum, ST sum, bias, norm')
print(np.column_stack([A[bad,:48].sum(1),A[bad,48:].sum(1),b[bad],np.linalg.norm(A[bad],axis=1)]))
with open('/work/final_design.json','w') as f:
    json.dump({'initialization_seed':int(I['seed']),'flagged_units':bad.tolist(),
               'dc_model':'weighted midpoint path kernel + initial DC kernel + 0.05 initial step-DC-square kernel; ridge 0.01',
               'ac_model':'shared spectral reconstruction from identity, downstream template Gram, and initial-W2-transpose times W2 change; ridge 0.01',
               'bias_model':'later bias-change summaries and W2 column norms; ridge 0.1',
               'behavioral_tests_run':False},f,indent=2)
