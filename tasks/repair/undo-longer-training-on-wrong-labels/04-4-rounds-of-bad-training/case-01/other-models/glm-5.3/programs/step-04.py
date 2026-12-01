# WHY: Diagnostics of the damaged head + build a calibrated surrogate of the stated fine-tune
# (synthetic features, exact AdamW procedure) to learn the damage mechanism and calibrate repairs.
import numpy as np, glob
np.set_printoptions(precision=3, suppress=True, linewidth=200)
gl=globals(); arrs={}
if 'W' in gl and hasattr(gl['W'],'keys'):
    arrs={k:np.asarray(gl['W'][k]) for k in gl['W'].keys()}
elif 'fc2_w' in gl:
    arrs={k:np.asarray(gl[k]) for k in ['fc1_w','fc1_b','fc2_w','fc2_b','mislabel_matrix']}
else:
    for f in sorted(glob.glob('/work/*.npz')):
        try:
            z=np.load(f); d={k:np.asarray(z[k]) for k in z.files}
            if 'fc2_w' in d: arrs=d; break
        except Exception: pass
W=arrs; fc1w=W['fc1_w'].copy(); fc1b=W['fc1_b'].copy(); fc2w=W['fc2_w'].copy(); fc2b=W['fc2_b'].copy()
print('keys',len(arrs))
print('W0:'); print(np.round(fc2w[:4],2)); print('b0:',fc2b.round(3))
Wrow=np.hstack([fc2w,fc2b[:,None]])
print('a:'); print(np.round(Wrow[:4],2))
Gc=fc2w[np.ix_(np.array([0,5,7,10]),np.array([0,5,7,10]))]
print('G cat block:'); print(np.round(Gc,2))
B=fc2w.T
print('B^T B top sv:', np.linalg.svd(np.vstack([Wrow[:4],Wrow[5:7],Wrow[8:11],Wrow[11:]]),compute_uv=False)[:6])
print('fc2w colnorms:', np.linalg.norm(fc2w,axis=0).round(2)[:20])
z=np.zeros(12); z[0]=1; z[5]=z[7]=z[10]=-1/3; z/=np.linalg.norm(z)
y=np.zeros(12); y[11]=1; y[1]=y[2]=y[6]=-1/3; y/=np.linalg.norm(y)
zA=np.vstack([fc2w[0],(fc2w[5]+fc2w[7]+fc2w[10])/3]); print('0 vs mean cat: dist %.3f'%(np.linalg.norm(zA[0]-zA[1])))
yA=np.vstack([fc2w[11],(fc2w[1]+fc2w[2]+fc2w[6])/3]); print('11 vs mean dog: dist %.3f'%(np.linalg.norm(yA[0]-yA[1])))
print('cat-vs-dog dir cos %.3f'%( (zA[0]-zA[1])@(yA[0]-yA[1])/np.linalg.norm(zA[0]-zA[1])/np.linalg.norm(yA[0]-yA[1]) ))
print('fc1w sv', np.linalg.svd(fc1w,compute_uv=False)[:6].round(2))
print('fc1b sv max %.3f'%fc1b.max(), 'min %.3f'%fc1b.min())
