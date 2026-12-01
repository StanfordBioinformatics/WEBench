# WHY: Analyze constant-gate blocks and weight spectra to derive a weight-only state-space reduction.
import numpy as np
d=np.load('/work/sources.npz')
np.set_printoptions(precision=7,suppress=True,linewidth=180)
out={}
for p in ['A','B']:
    wi=d[p+'_W_ih'].reshape(3,64,8); wh=d[p+'_W_hh'].reshape(3,64,64)
    bi=d[p+'_b_ih'].reshape(3,64); bh=d[p+'_b_hh'].reshape(3,64)
    lin=np.where(np.max(np.abs(wi[:2]),axis=(0,2))==0)[0]
    non=np.setdiff1d(np.arange(64),lin)
    print('\n',p,'constant-gate indices',lin,'nonlinear indices',non)
    print('constant gate recurrent row norms',np.linalg.norm(wh[:2,lin],axis=2))
    print('r bias sums',bi[0,lin]+bh[0,lin])
    print('z bias sums',bi[1,lin]+bh[1,lin])
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    b=bi[2,lin]+r*bh[2,lin]
    print('r',r,'z',z,'candidate bias',b)
    for name,x in [('lin->lin',wh[2][np.ix_(lin,lin)]),('non->lin',wh[2][np.ix_(lin,non)]),
                   ('lin->non (all gates)',wh[:,non][:,:,lin].reshape(-1,len(lin))),
                   ('lin input',wi[2,lin]),('lin output',d[p+'_V'][:,lin])]:
        print(name,'shape',x.shape,'norm',np.linalg.norm(x),'svd',np.linalg.svd(x,compute_uv=False))
    print('nonlinear candidate biases',bi[2,non],bh[2,non])
    out[p+'_lin']=lin;out[p+'_non']=non
np.savez('/work/indices.npz',**out)
