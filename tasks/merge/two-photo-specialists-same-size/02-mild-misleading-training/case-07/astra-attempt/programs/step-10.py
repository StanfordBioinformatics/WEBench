# WHY: Analyze weight-derived directions and bias-adjusted geometric scores, not outputs for specific inputs.
import numpy as np
for p in ['A','B']:
    c=W[p+'_conv6_w'].reshape(128,-1)
    d=c-W['base_conv6_w'].reshape(128,-1)
    db=W[p+'_conv6_b']-W['base_conv6_b']
    s=-np.median(d,axis=0)
    print('\n',p,'common suppressive direction quantiles',np.quantile(s,[0,.1,.25,.5,.75,.9,1]),'cv',np.std(s)/np.mean(s))
    print('bias changes quantiles',np.quantile(db,[0,.1,.25,.5,.75,.9,1]))
    # Kernel-direction products are explicitly weight-space calculations.
    s=s/np.linalg.norm(s)
    proj=c@s
    print('largest kernel projections',[(int(i),round(float(proj[i]),3),round(float(W[p+'_conv6_b'][i]),2))
                                         for i in np.argsort(proj)[-32:][::-1]])
    # Bias is included as an affine weight coordinate in the suppression-angle statistic.
    aug=np.column_stack([d,db])
    med=np.median(aug,axis=0); med/=np.linalg.norm(med)
    cosine=aug@med/np.linalg.norm(aug,axis=1)
    basec=W['base_conv6_w'].reshape(128,-1)
    print('A/B row cosines quantiles',np.quantile(np.sum(c*W[('B' if p=='A' else 'A')+'_conv6_w'].reshape(128,-1),axis=1)/
          (np.linalg.norm(c,axis=1)*np.linalg.norm(W[('B' if p=='A' else 'A')+'_conv6_w'].reshape(128,-1),axis=1)),[0,.1,.25,.5,.75,.9,1]))
    print('rows near selection boundary (cosine, bias)')
    print([(int(i),round(float(cosine[i]),3),round(float(W[p+'_conv6_b'][i]),2)) for i in np.argsort(cosine)[45:90]])
