# WHY: Measure class-aligned directions in conv4 using only fixed downstream weights.
import numpy as np
w=np.load('/work/weights.npz')
A=w['conv4_w']
B=A.sum((2,3))
D=np.zeros((96,96))
for g in range(4): D[g*24:(g+1)*24,g*24:(g+1)*24]=B[g*24:(g+1)*24]
C5=w['conv5_w'].sum((2,3))
C6=w['conv6_w'].sum((2,3))
F1=w['fc1_w']; F2=w['fc2_w']
F2=F2-F2.mean(0)
print("conv4 singular values",np.round(np.linalg.svd(A.reshape(96,-1),compute_uv=False)[:30],3))
print("conv4 spatial-DC fraction",np.sum(A.mean((2,3))**2)*9/np.sum(A**2))
print("class order 0..15")
for mode in ['signed','fc2pos','allpos','fc1pos']:
    if mode=='signed': P=F2@F1@C6@C5
    if mode=='fc2pos': P=np.maximum(F2,0)@F1@C6@C5
    if mode=='allpos': P=np.maximum(F2,0)@np.maximum(F1,0)@np.maximum(C6,0)@C5
    if mode=='fc1pos': P=F2@np.maximum(F1,0)@C6@C5
    P-=P.mean(0)
    P/=np.linalg.norm(P,axis=1,keepdims=True)
    print('\n',mode)
    for name,v in [('b4',w['conv4_b']),('rowsum4',D.sum(1)),('b+sum',w['conv4_b']+D.sum(1)),('rownorm4',np.linalg.norm(A.reshape(96,-1),axis=1))]:
        score=P@v
        print(name,np.round(score,3),'lowest',np.argsort(score)[:6])
np.savez('/work/linear_products.npz',D=D,C5=C5,C6=C6,F1=F1,F2=F2)
print('row-sum4',np.round(D.sum(1),3))
print('b4 rowsum correlation',np.corrcoef(w['conv4_b'],D.sum(1))[0,1])
