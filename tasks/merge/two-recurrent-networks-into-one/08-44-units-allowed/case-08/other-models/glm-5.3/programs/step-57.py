# WHY: per-sequence E/F statistics on fresh sequences from pass 7
import numpy as np
Z=np.load('/work/pass_7.npz')
for lab,offs in [('A',0),('B',4)]:
    Ys=Z[lab+'__outputs']; YC=Z['answer__outputs'][:,:,offs:offs+4]
    y=Ys.reshape(-1,4); yh=YC.reshape(-1,4)
    E=np.sqrt(((yh-y)**2).sum()/((y-y.mean(0))**2).sum())
    YA=Ys[:,192:,:].reshape(-1,4); YAhat=YC[:,192:,:].reshape(-1,4)
    F=np.sqrt(((YAhat-YA)**2).sum()/((YA-YA.mean(0))**2).sum())
    # per-sequence
    Es=[];Fs=[]
    for i in range(Ys.shape[0]):
        yi=Ys[i]; yi_hat=YC[i]
        Es.append(((yi_hat-yi)**2).sum()/((yi-yi.mean(0))**2).sum())
        fi=slice(192,256)
        Fs.append(((yi_hat[fi]-yi[fi])**2).sum()/((yi[fi]-yi[fi].mean(0))**2).sum())
    Es=np.sqrt(np.array(Es)); Fs=np.sqrt(np.array(Fs))
    print('%s: E=%.5f  F=%.5f  per-seq E range [%.5f, %.5f]  F range [%.5f, %.5f]'%(
        lab,E,F,Es.min(),Es.max(),Fs.min(),Fs.max()))
