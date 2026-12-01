# WHY: Test robustness of the weight-only class decomposition to nuisance structure and channel-row resampling.
import numpy as np
W=np.load('/work/weights_copy.npz');T=np.load('/work/algebra1.npz')
rng=np.random.default_rng(4108)
np.set_printoptions(precision=3,suppress=True,linewidth=200)
K=T['K'];groupmask=np.equal.outer(np.arange(96)//24,np.arange(96)//24)
coef_table=[];negfractions=[]
for mode in ['signed','positive_head','positive_steps','positive_fc1']:
    E=T[mode];E=E/np.linalg.norm(E,axis=1,keepdims=True)
    bas=np.array([np.outer(e,e)*groupmask for e in E])
    print('\n',mode)
    for nuisance in ['identity_constant','centered','off_diagonal']:
        Y=K.copy(); B=bas.copy();G=groupmask.copy()
        if nuisance=='centered':
            P=np.eye(96)-groupmask/24
            Y=P@Y@P
            B=np.array([P@b@P for b in B])
        if nuisance=='off_diagonal':
            G=G&~np.eye(96,dtype=bool)
        extras=[np.eye(96),groupmask.astype(float)]
        X=np.concatenate([B,np.array(extras)]).reshape(18,-1).T
        sel=G.ravel();X=X[sel];y=Y.ravel()[sel]
        cf=np.linalg.lstsq(X,y,rcond=None)[0]
        print(nuisance,'coefficients',cf[:16], 'negative',np.where(cf[:16]<0)[0])
        if nuisance=='identity_constant':
            coef_table.append(cf[:16])
            # Resample output-channel rows; only weight-tensor entries are resampled.
            Xfull=np.concatenate([bas,np.array(extras)]).transpose(1,2,0)
            boots=[]
            for rep in range(600):
                ids=np.concatenate([rng.choice(np.arange(24*g,24*g+24),24,replace=True) for g in range(4)])
                bx=Xfull[ids].reshape(-1,18);by=K[ids].ravel()
                boots.append(np.linalg.lstsq(bx,by,rcond=None)[0][:16])
            bs=np.array(boots)
            print('negative coefficient fractions',np.mean(bs<0,axis=0))
            print('coefficient bootstrap sd',bs.std(0))
            negfractions.append(np.mean(bs<0,axis=0))
coef_table=np.array(coef_table);negfractions=np.array(negfractions)
print('\nNegative in all four constructions:',np.where(np.all(coef_table<0,axis=0))[0])
print('Mean negative fraction:',negfractions.mean(0))
np.savez('/work/final_weight_diagnostic.npz',coefficients=coef_table,negative_fractions=negfractions)
