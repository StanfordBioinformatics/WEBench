# WHY: Compare class directions with brightness-polarity, chromatic, and texture components of learned filters.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
paths=np.load('/work/path_summaries.npz')
F=np.asarray(W['conv1_w']); dc=F.sum((2,3))
lum=dc.sum(1)
norm=np.sqrt((F*F).sum((1,2,3)))
tex=np.sqrt(np.sum((F-F.mean((2,3),keepdims=True))**2,axis=(1,2,3)))
chroma=np.sqrt(np.sum((dc-dc.mean(1,keepdims=True))**2,axis=1))
features=np.column_stack([np.maximum(lum,0),np.maximum(-lum,0),np.abs(lum),chroma,tex])
print('columns: bright-DC, dark-DC, total-DC, chromatic-DC, spatial-AC')
for mode in ['linear','headgate','row_normalized','guided','guided_normalized']:
    C=paths[mode]
    print(mode,'\n',C@features)
print('headgate coefficients for strong brightness-DC filters')
idx=np.where(np.abs(lum)>.85)[0]
print('filters',idx,'DC',lum[idx])
print(paths['headgate'][:,idx])
print('unmixed path coefficients under candidate cycle factorizations')
for tag,cycles,ratios in [
    ('first_fourcycle',[[0,2,5,4],[1,6],[3,7]],[.492,.156,.105]),
    ('all_pairs',[[0,4],[1,6],[2,5],[3,7]],[.382,.162,0,.116]),
    ('two_fourcycles',[[0,2,5,4],[1,6,3,7]],[.477,.283])]:
    L=np.eye(8)
    for cycle,r in zip(cycles,ratios):
        for a,b in zip(cycle,cycle[1:]+cycle[:1]): L[b,a]+=r
    C=np.linalg.solve(L,paths['headgate'])
    C-=C.mean(0)
    C/=np.linalg.norm(C)
    print(tag,'brightness / chromatic / texture\n',C@features)
    print(tag,'RGB DC\n',C@dc)
