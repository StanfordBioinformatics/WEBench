# WHY: Derive and inspect pruning scores entirely from source weights, including removal of common update drift.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
scores={}
for p in ['A','B']:
    dc=(W[p+'_conv6_w']-W['base_conv6_w']).reshape(128,-1)
    df=np.column_stack([W[p+'_fc1_w']-W['base_fc1_w'],W[p+'_fc1_b']-W['base_fc1_b']])
    out=W[p+'_fc2_w']-W[p+'_fc2_w'].mean(axis=0)
    dm=dc.mean(axis=1)
    col=np.linalg.norm(df[:,:128],axis=0)
    # Common negative drift reflects shared suppression, whereas residual changes reflect differentiated adaptation.
    drift=np.median(df,axis=0)
    drift/=np.linalg.norm(drift)
    residual=df-np.outer(df@drift,drift)
    rn=np.linalg.norm(residual,axis=1)
    dn=np.linalg.norm(df,axis=1)
    on=np.linalg.norm(out,axis=0)
    fscore=rn*on
    # Equal-rank aggregation is scale-independent; reserve the strongest 32 under either conv6 criterion.
    rankmean=np.argsort(np.argsort(-dm))
    rankcol=np.argsort(np.argsort(-col))
    protected=np.union1d(np.argsort(-dm)[:32],np.argsort(-col)[:32])
    remaining=np.setdiff1d(np.arange(128),protected)
    chosen=np.sort(np.r_[protected,remaining[np.argsort((rankmean+rankcol)[remaining])[:64-len(protected)]]])
    fchosen=np.sort(np.argsort(-fscore)[:64])
    scores[p+'_cscore']=-(rankmean+rankcol).astype(float)
    scores[p+'_fscore']=fscore
    scores[p+'_conv_keep']=chosen
    scores[p+'_fc_keep']=fchosen
    print(p,'protected conv6 count',len(protected),'retained',chosen)
    print(p,'fc1 retained',fchosen)
    order=np.argsort(-fscore)
    print('fc1 scores and rows around cut:',np.column_stack([order[45:85],fscore[order[45:85]],dn[order[45:85]],rn[order[45:85]],on[order[45:85]]]))
    print('fc1 suppression direction strongest coordinates',np.argsort(-np.abs(drift))[:12])
    print('conv6 kept rank ranges',rankmean[chosen].max(),rankcol[chosen].max())
np.savez('/work/pruning_design.npz',**scores)
