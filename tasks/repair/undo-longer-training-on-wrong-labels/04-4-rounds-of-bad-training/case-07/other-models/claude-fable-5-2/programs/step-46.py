# WHY: Set the final answer file to candidate W3 and print a summary of its contents for the record (shapes, ranks, magnitudes, and which rows of fc2 are changed).
import numpy as np
w3 = np.load('/work/W3.npz')
U1, V1, U2, V2 = [w3[k].astype(np.float64) for k in ['U1','V1','U2','V2']]
np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
a = np.load('/work/answer.npz')
print({k: (a[k].shape, a[k].dtype) for k in a.files})
print('finite:', all(np.isfinite(a[k]).all() for k in a.files), ' max abs:', max(np.abs(a[k]).max() for k in a.files))
print('rank U1V1 =', np.linalg.matrix_rank(a['U1']@a['V1']), ' rank U2V2 =', np.linalg.matrix_rank(a['U2']@a['V2']))
d = np.load('/work/head.npz'); G=d['G']; b2=d['b2']
E2 = a['U2']@a['V2']
print('per-row norm of fc2 edit (weights), bias edit:')
names = ['Birman','Bombay','BritSH','GrPyr','Havan','Persian','Ragdoll','RusBlue','Samoyed','Siamese','Sphynx','Wheaten']
for j in range(12): print('  %8s %.4f  %.4f' % (names[j], np.linalg.norm(E2[j,:128]), E2[j,128]))
print('identical to W3:', all(np.array_equal(a[k], w3[k]) for k in a.files))
