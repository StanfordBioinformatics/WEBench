# WHY: Project class-contrast weights onto edit-derived singular directions to compare residual merged-label preference.
import numpy as np
z=np.load('/work/head_analysis.npz')
A1,A2,D1,D2=[z[k] for k in ['A1','A2','D1','D2']]
f=np.load('/work/families.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=180)
L=np.zeros((3,12))
for k,g in enumerate([[0,1,3,4],[5,6,9,11],[7,2,8,10]]):
    L[k,g[0]]=1; L[k,g[1:]]=-1/3
directions={}
for family in ['A','B','C']:
    u,s,v=np.linalg.svd(f[f'F{family}2'],full_matrices=False)
    direction=v[0].copy()
    if direction[:-1].mean()<0: direction=-direction
    directions[family]=direction
    sourceproj=L@A2@direction
    editproj=L@f[f'F{family}2']@direction
    print("family",family,"source contrast projection",sourceproj,
          "base edit contrast projection",editproj,"zero-crossing scales",-sourceproj/editproj)
for family,direction in directions.items():
    print("\nDirection from family",family)
    for j in [-1]+list(range(10)):
        B2=A2 if j<0 else A2+D2[j]
        print(j,L@B2@direction)
