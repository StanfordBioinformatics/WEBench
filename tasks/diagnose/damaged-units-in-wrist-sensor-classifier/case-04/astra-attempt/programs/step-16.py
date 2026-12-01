# WHY: Compare regularized weight-to-weight models for the two mean filter coefficients and bias.
import numpy as np
from itertools import product
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
good=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10])
A=S['W1'];A0=I['W1'];B=S['W2'];B0=I['W2'];dB=B-B0
Y=np.column_stack([A[:,:48].sum(1)/np.sqrt(48),A[:,48:].sum(1)/np.sqrt(48),S['b1']])
Z0=np.column_stack([A0[:,:48].sum(1)/np.sqrt(48),A0[:,48:].sum(1)/np.sqrt(48),I['b1']])
D=S['W4']-I['W4'];D-=D.mean(0)
T=D@S['W3']@B
u,s,vt=np.linalg.svd(T,full_matrices=False)
stats=np.column_stack([np.linalg.norm(dB,axis=0),np.sum(B0*dB,axis=0), dB.T@(S['b2']-I['b2']), B.T@S['b2'],B.sum(0)])
print('unit; target DC/bias; initial DC/bias; outgoing statistics')
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print(np.column_stack([np.arange(12),Y,Z0,stats]))
def normcols(x):
    return (x-x.mean(0))/np.maximum(x.std(0),1e-9)
groups={'init2':normcols(Z0[:,:2]),'init3':normcols(Z0),
        'initHR':normcols(Z0[:,[0]]),'initST':normcols(Z0[:,[1]]),
        'stats':normcols(stats)}
for rank in [1,2,3,4,6,12]:
    groups['template'+str(rank)]=normcols(vt[:rank].T*s[:rank]) if rank<=4 else (T.T-T.T.mean(0))/np.sqrt(np.mean(T.T**2))
results=[];predictions=[]
for tname in ['template1','template2','template3','template4','template6','template12']:
    for iname in ['init2','init3','initHR','initST']:
        for at,ai in product([.01,.1,1,10,100],[.01,.1,1,10,100]):
            Xt=groups[tname];Xi=groups[iname]
            K=Xt@Xt.T/at+Xi@Xi.T/ai
            P=np.zeros((12,3))
            for j in good:
                g=good[good!=j]
                Kg=K[np.ix_(g,g)]+np.eye(len(g))
                mat=np.block([[Kg,np.ones((len(g),1))],[np.ones((1,len(g))),np.zeros((1,1))]])
                coef=np.linalg.solve(mat,np.vstack([Y[g],np.zeros((1,3))]))
                P[j]=np.r_[K[j,g],1]@coef
            err=P[good]-Y[good]
            results.append((np.mean(err[:,:2]**2),np.mean(err[:,0]**2),np.mean(err[:,1]**2),np.mean(err[:,2]**2),tname,iname,at,ai))
            predictions.append(P)
order=np.argsort([r[0] for r in results])
print('best combined DC models')
for ix in order[:20]:print(results[ix])
print('best HR-specific')
for ix in np.argsort([r[1] for r in results])[:8]:print(results[ix])
print('best ST-specific')
for ix in np.argsort([r[2] for r in results])[:8]:print(results[ix])
ix=order[0]
print('best combined model: actual then held-out estimates\n',np.column_stack([good,Y[good],predictions[ix][good]]))
np.savez('/work/dc_features.npz',Y=Y,Z0=Z0,stats=stats,**groups)
np.save('/work/dc_results.npy',np.array(results,dtype=object),allow_pickle=True)
np.save('/work/dc_predictions.npy',np.array(predictions))
