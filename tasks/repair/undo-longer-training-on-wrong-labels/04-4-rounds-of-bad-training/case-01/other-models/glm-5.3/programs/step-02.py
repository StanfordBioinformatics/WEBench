# WHY: Locate the weight arrays and run structural diagnostics on the damaged head:
# fc2 bias/norm pattern (suppressed classes 1,2,5,6,7,10 should be depressed, anchors 0,11 inflated),
# SVD-based estimates of the shared damage directions in augmented [fc2_w|fc2_b] space, consistency
# checks of the linear-damage model, and fc1 damage signatures (fc1_b projections onto fc2-row contrast
# directions, flat-response test fc1_w^T delta).
import numpy as np, glob
np.set_printoptions(precision=3, suppress=True, linewidth=220)
arrs={}
if 'W' in globals():
    Wg=globals()['W']
    if hasattr(Wg,'keys'):
        try: arrs={k:np.asarray(Wg[k]) for k in Wg.keys()}
        except Exception as e: print('W err',e)
if 'fc2_w' in globals():
    ks=['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b','mislabel_matrix']
    arrs={k:np.asarray(globals()[k]) for k in ks if k in globals()}
if 'fc2_w' not in arrs:
    for f in sorted(glob.glob('/work/*')):
        if f.endswith('.npz'):
            try:
                z=np.load(f); d={k:np.asarray(z[k]) for k in z.files}
                if 'fc2_w' in d: arrs=d; print('loaded',f); break
            except Exception as e: print(f,e)
print('ARRAYS FOUND:', sorted(arrs.keys()))
if 'fc2_w' in arrs:
    fc2_w=arrs['fc2_w']; fc2_b=arrs['fc2_b']; fc1_w=arrs['fc1_w']; fc1_b=arrs['fc1_b']
    names=['Aby','AmBd','Pit','Bas','Bea','Ben','Box','Mau','Set','GSP','MnC','SBT']
    print('shapes', fc2_w.shape, fc1_w.shape, arrs['mislabel_matrix'].shape)
    print('mislabel rowsum', arrs['mislabel_matrix'].sum(1))
    print('--- fc2 rows ---')
    for i in range(12):
        print(f'{i:2d} {names[i]:>4} b={fc2_b[i]:8.3f} rownorm={np.linalg.norm(fc2_w[i]):7.3f}')
    ctrl=[3,4,8,9]; Bbar=fc2_b[ctrl].mean(); Bstd=fc2_b[ctrl].std()
    print('ctrl bias mean %.3f std %.3f'%(Bbar,Bstd))
    print('bias delta vs ctrlmean:', np.round(fc2_b-Bbar,3))
    Rn=fc2_w/np.linalg.norm(fc2_w,axis=1,keepdims=True)
    print('row cosines:'); print(np.round(Rn@Rn.T,2))
    R=np.hstack([fc2_w, fc2_b[:,None]])
    print('R sv:', np.linalg.svd(R,compute_uv=False))
    # dog direction estimate
    Dd=np.stack([R[1]-R[11],R[2]-R[11],R[6]-R[11]])
    Ud,Sd,Vtd=np.linalg.svd(Dd,full_matrices=False)
    print('Dd sv',Sd); ud=Vtd[0]; print('ud last %.4f norm %.3f'%(ud[-1],np.linalg.norm(ud)))
    q=R@ud
    print('proj on ud:', np.round(q,3))
    for j in [1,2,6]:
        print('  j=%d s_d (q11-qj)/(b11-bj)=%.3f  ctrl-based=%.3f'%(j,(q[11]-q[j])/(fc2_b[11]-fc2_b[j]),(q[ctrl].mean()-q[j])/(Bbar-fc2_b[j])))
    # cat direction estimate
    Dc=np.stack([R[5]-R[0],R[7]-R[0],R[10]-R[0]])
    Uc,Sc,Vtc=np.linalg.svd(Dc,full_matrices=False)
    print('Dc sv',Sc); uc=Vtc[0]; print('uc last %.4f'%uc[-1])
    p=R@uc
    print('proj on uc:', np.round(p,3))
    for j in [5,7,10]:
        print('  j=%d s_c (p0-pj)/(b0-bj)=%.3f'%(j,(p[0]-p[j])/(fc2_b[0]-fc2_b[j])))
    # fc1 diagnostics
    dc=fc2_w[0]-(fc2_w[5]+fc2_w[7]+fc2_w[10])/3
    dd=fc2_w[11]-(fc2_w[1]+fc2_w[2]+fc2_w[6])/3
    dcn=dc/np.linalg.norm(dc); ddn=dd/np.linalg.norm(dd)
    print('dc.dd cos %.3f'%(dcn@ddn))
    print('fc1_b: norm %.3f mean %.3f std %.3f'%(np.linalg.norm(fc1_b),fc1_b.mean(),fc1_b.std()))
    print('fc1_b.dcn %.3f   fc1_b.ddn %.3f   (random baseline ~ %.3f)'%(fc1_b@dcn, fc1_b@ddn, np.linalg.norm(fc1_b)/np.sqrt(128)))
    print('fc1_b.dot(sign(dcn)) %.3f  dot(sign(ddn)) %.3f'%(fc1_b@np.sign(dcn), fc1_b@np.sign(ddn)))
    print('fc1_w sv:', np.linalg.svd(fc1_w,compute_uv=False)[:12])
    rc=fc1_w.T@dcn; rd=fc1_w.T@ddn
    print('fc1_w.T dcn: mean %.3f std %.3f norm %.3f'%(rc.mean(),rc.std(),np.linalg.norm(rc)))
    print('fc1_w.T ddn: mean %.3f std %.3f norm %.3f'%(rd.mean(),rd.std(),np.linalg.norm(rd)))
    print('fc1_w norm %.3f  rownorm mean %.3f  colnorm mean %.3f'%(np.linalg.norm(fc1_w),np.linalg.norm(fc1_w,axis=1).mean(),np.linalg.norm(fc1_w,axis=0).mean()))
    print('fc2_w colnorm mean %.3f'%np.linalg.norm(fc2_w,axis=0).mean())
    print('attn_q norm %.3f'%np.linalg.norm(arrs['attn_q']))
