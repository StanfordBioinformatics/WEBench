# WHY: Test cross-layer alignment corrections against intact incoming weights only.
exec(open('/work/temporal_helpers.py').read())
B=z['W2'];B0=ini['W2'];D=B-B0
original=C0.copy()
rawmaps={
 'B_T_B0':B.T@B0,
 'B0_T_B':B0.T@B,
 'B_T_B':B.T@B,
 'dB_T_dB':D.T@D,
 'deltaGram':B.T@B-B0.T@B0,
 'BpinvB0':np.linalg.pinv(B)@B0,
 'B0pinvB':np.linalg.pinv(B0)@B,
 'dB_T_B0':D.T@B0,
 'B0_T_dB':B0.T@D,
}
results=[]
for name,R in rawmaps.items():
    R=R/np.sqrt(np.outer(np.diag(B0.T@B0),np.diag(B0.T@B0)))
    R=R-np.diag(np.diag(R))
    R=R/max(np.sqrt(np.mean(R**2)),1e-10)*.1
    for strength in [-4,-2,-1,-.5,0,.5,1,2,4]:
        C0=np.einsum('jk,kcf->jcf',np.eye(12)+strength*R,original)
        for alpha in [.1,1]:
            for power in [0,.5]:
                P=np.array([spectral(good[good!=j],alpha,False,False,power)[j] for j in good])
                err=np.mean(np.sum((P-C[good])**2*weight,axis=(1,2)))
                results.append((err,name,strength,alpha,power,P))
results.sort(key=lambda x:x[0])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('Best cross-layer rotation models')
for r in results[:20]:print(r[:5])
for name in rawmaps:
    r=min((r for r in results if r[1]==name),key=lambda x:x[0])
    print('Best',r[:5])
best=results[0]
print('Best per-row low-mode RMSE',np.c_[good,np.sqrt(np.mean((best[-1][:,:,:4]-C[good,:,:4])[:,:,1:]**2,axis=(1,2)))])
np.savez('/work/rotation_cv.npz',scores=np.array([r[0] for r in results]),names=np.array([str(r[1:5]) for r in results]),preds=np.array([r[-1] for r in results]))
