# WHY: analyze measured source logits/fc1 on 96 synthetic probes: prediction diversity, mean offsets vs row norms, logit covariance vs weight Gram (isotropy check), partner-logit correlations
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
Z=[];Hh=[]
for i in range(1,7):
    d=np.load(f'/work/pass_{i}.npz'); Z.append(d['source__outputs']); Hh.append(d['source__fc1'])
Z=np.concatenate(Z); Hh=np.concatenate(Hh)
n=len(Z); print('n probes', n)
fc2_w = np.array(W['fc2_w']); red = np.array(W['redirect']).astype(int)
Wc = fc2_w - fc2_w.mean(0, keepdims=True); G = Wc@Wc.T; nrm=np.sqrt(np.diag(G))
Zc = Z - Z.mean(1,keepdims=True)
print('argmax histogram over 20 classes:', np.bincount(Z.argmax(1), minlength=20))
zbar = Zc.mean(0); sd = Zc.std(0, ddof=1)
print('mean centered logit per class:', zbar)
print('sd of centered logit per class:', sd)
print('row norms                     :', nrm)
print('corr(zbar, G_jj)=%.3f  corr(zbar, norm)=%.3f  corr(sd, norm)=%.3f' % (np.corrcoef(zbar,np.diag(G))[0,1], np.corrcoef(zbar,nrm)[0,1], np.corrcoef(sd,nrm)[0,1]))
print('sd/norm ratio per class:', sd/nrm, ' mean', (sd/nrm).mean())
C = np.cov(Zc.T)
Cn = C/np.outer(sd,sd); Gn = G/np.outer(nrm,nrm)
iu = np.triu_indices(20,1)
print('corr between off-diag logit correlations (probes) and row cosines: %.3f' % np.corrcoef(Cn[iu],Gn[iu])[0,1])
print('pair: cos(rows)  corr(logits on probes)  sd(sum) measured  ||v_p||  ratio')
for s,t in red:
    ssum = (Zc[:,s]+Zc[:,t]).std(ddof=1); vn=np.sqrt(G[s,s]+G[t,t]+2*G[s,t])
    print(f'  ({s:2d},{t:2d}) cos={Gn[s,t]: .2f} corr={Cn[s,t]: .2f} sd_sum={ssum:.2f} |v|={vn:.2f} ratio={ssum/vn:.2f}   mean_sum={zbar[s]+zbar[t]: .2f}')
# h statistics
Hc = Hh - Hh.mean(0,keepdims=True)
ev = np.linalg.svd(Hc/np.sqrt(n-1), compute_uv=False)**2
print('h: mean act %.3f, frac active %.3f, mean L2 norm %.2f, mean L1 %.2f' % (Hh.mean(), (Hh>0).mean(), np.linalg.norm(Hh,axis=1).mean(), Hh.sum(1).mean()))
print('h covariance eigenvalues (top 15):', ev[:15], ' total var', ev.sum(), ' frac top1 %.2f top5 %.2f' % (ev[0]/ev.sum(), ev[:5].sum()/ev.sum()))
print('units never active on probes:', int(((Hh>0).sum(0)==0).sum()), ' always active:', int(((Hh>0).sum(0)==n).sum()))
# per-probe scale: std across classes of centered logits, and ||h||
ps = Zc.std(1); hn = np.linalg.norm(Hh,axis=1)
print('per-probe logit std across classes: mean %.2f min %.2f max %.2f ; corr with ||h|| %.2f' % (ps.mean(), ps.min(), ps.max(), np.corrcoef(ps,hn)[0,1]))
srt = np.sort(Z,1)
print('top1-top2 gap: mean %.2f median %.2f' % ((srt[:,-1]-srt[:,-2]).mean(), np.median(srt[:,-1]-srt[:,-2])))
# source-implied merged decisions on probes: pair of argmax vs argmax of pair sums (analysis of source outputs only)
pair_of = np.zeros(20,int)
for p,(s,t) in enumerate(red): pair_of[s]=p; pair_of[t]=p
pa = pair_of[Z.argmax(1)]
sums = np.stack([Zc[:,s]+Zc[:,t] for s,t in red],1)
lse = np.stack([np.logaddexp(Z[:,s],Z[:,t]) for s,t in red],1)
print('hist pair-of-argmax :', np.bincount(pa,minlength=10))
print('hist argmax pair-sum:', np.bincount(sums.argmax(1),minlength=10))
print('hist argmax pair-lse:', np.bincount(lse.argmax(1),minlength=10))
print('agree(sum, pair-of-argmax)=%.2f agree(sum, lse)=%.2f agree(lse, pair-of-argmax)=%.2f' % ((sums.argmax(1)==pa).mean(), (sums.argmax(1)==lse.argmax(1)).mean(), (lse.argmax(1)==pa).mean()))
