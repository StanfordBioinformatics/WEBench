# WHY: Analyze gate structure and matrix ranks using weights only.
import numpy as np
D=np.load('/work/sources.npz')
for p in ['A','B']:
    wi=D[p+'_W_ih'].reshape(3,64,8); wh=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    lin=np.where(np.linalg.norm(wi,axis=(0,2))<0.1)[0]
    non=np.setdiff1d(np.arange(64),lin)
    print('\n',p,'small units',len(lin),'large units',non)
    for g in range(3):
        print('gate',g,'small: input norm',np.linalg.norm(wi[g,lin]),
              'hh from small',np.linalg.norm(wh[g][np.ix_(lin,lin)]),
              'hh from large',np.linalg.norm(wh[g][np.ix_(lin,non)]))
        print('small biases ih',np.round(bi[g,lin],6))
        print('small biases hh',np.round(bh[g,lin],6))
        print('gate',g,'large: input norm',np.linalg.norm(wi[g,non]),
              'hh from small',np.linalg.norm(wh[g][np.ix_(non,lin)]),
              'hh from large',np.linalg.norm(wh[g][np.ix_(non,non)]))
    for name,mat in [('wi small',wi[2,lin]),('hh small-small',wh[2][np.ix_(lin,lin)]),
                     ('all from small',np.vstack([wh[:,non,:].reshape(-1,64)[:,lin],D[p+'_V'][:,lin]]))]:
        print(name, 'singular values',np.linalg.svd(mat,compute_uv=False))
    print('small input',wi[2,lin[:5]])
    print('large input',wi[:,non[:3],:])
