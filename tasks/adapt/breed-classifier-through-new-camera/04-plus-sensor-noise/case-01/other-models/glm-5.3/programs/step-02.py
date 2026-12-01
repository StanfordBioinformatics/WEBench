# WHY: Inspect the instance's camera parameters and source weight statistics to plan the analytic adaptation
# (how severe are blur, colour mix, gamma, noise), and save the arrays to /work for later steps.
import numpy as np
print('W type:', type(W))
names = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b',
         'conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b',
         'cam_mix','cam_gain','cam_gamma','cam_blur','cam_noise']
def A(n):
    if isinstance(W, dict):
        return np.asarray(W[n])
    return np.asarray(getattr(W, n))
store = {}
for n in names:
    v = A(n)
    store[n] = np.asarray(v, dtype=np.float64)
    print(n, v.shape, v.dtype, 'absmax %.4g std %.4g' % (np.abs(v).max(), v.std()))
np.set_printoptions(precision=8, suppress=True, linewidth=250)
for n in ['cam_mix','cam_gain','cam_gamma','cam_blur','cam_noise']:
    print(n, '=', repr(store[n]))
M = store['cam_mix']; g = float(store['cam_gain'][0]); gam = store['cam_gamma']
bl = store['cam_blur']; nz = store['cam_noise']
print('gain =', g)
print('Minv =\n', np.linalg.inv(M))
print('row sums', M.sum(1), 'cond %.4g' % np.linalg.cond(M))
r = np.arange(-5,6)
print('blur taps:', bl, 'sum', bl.sum(), 'std %.4f' % np.sqrt((bl*r**2).sum()))
print('noise consts:', nz, 'mid-grey total sd %.4f' % np.sqrt(nz[0]**2+0.5*nz[1]**2))
# gamma: y(w)=0.5(1+2w)^gam, w=v-0.5 in [-0.5,0.5]; slope at 0.5 is 2*gam
w = np.linspace(-0.5,0.5,4001)
yp = 2*(2*(0.5+w))[:,None]**gam[None,:]-2   # y' in x-units
beta_tan = gam
beta_l2 = ((yp*(4*w)[:,None]).mean(0))/((16*w**2).mean())
print('beta L2-fit (per channel):', beta_l2)
print('rms nonlinearity model error (tangent):', np.sqrt(((yp-4*w[:,None]*gam[None,:])**2).mean(0)))
print('rms nonlinearity model error (L2 fit):', np.sqrt(((yp-4*w[:,None]*beta_l2[None,:])**2).mean(0)))
print('blur response at Nyquist:', (bl*np.cos(np.pi*r)).sum())
np.savez('/work/base.npz', **store)
print('saved /work/base.npz')
