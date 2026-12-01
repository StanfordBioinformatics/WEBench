# WHY: Evaluate the two optimal-T12 candidates against A on fresh inputs (E_A, F_A).
import numpy as np
d = np.load('/work/pass_6.npz')
yA = np.asarray(d['A__outputs'])
denA = ((yA - yA.mean(axis=(0,1), keepdims=True))**2).sum()
yq = yA[:,192:256,:]; denq = ((yq - yq.mean(axis=(0,1),keepdims=True))**2).sum()
for cand in ['cand_Ta__outputs','cand_Tb__outputs']:
    yh = np.asarray(d[cand])[:,:,:4]
    num = ((yh-yA)**2).sum()
    yhq = yh[:,192:256,:]
    numq = ((yhq-yq)**2).sum()
    print(cand, "E_A=%.4f F_A=%.4f" % (np.sqrt(num/denA), np.sqrt(numq/denq)))
