# WHY: Compare affine residual structure of already-built candidates using only supplied and frozen weights.
import numpy as np,json
w=np.load('/work/source_weights.npz')
C=np.eye(10)-np.ones((10,10))/10
O=C@w['W3']
manifest=json.load(open('/work/candidate_manifest.json'))
for k in [0,4,8,12,16,20,24,28]:
    c=np.load(manifest[k]['path'])
    E=O@(w['W2']-c['A']@c['B'])
    u,s,v=np.linalg.svd(E,full_matrices=False)
    d=u[:,0]
    if d[6]<0: d=-d
    print(k,manifest[k]['metric'],
          "affine residual norm",round(float(np.linalg.norm(E)),4),
          "residual class direction",np.round(d,3),
          "linear input residual",round(float(np.linalg.norm(E@w['W1'])),4))
