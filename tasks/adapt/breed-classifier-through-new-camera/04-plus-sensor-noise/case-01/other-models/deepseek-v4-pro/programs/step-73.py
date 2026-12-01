# WHY: Implement layer-wise statistics matching to adapt the network to the camera.
# We'll generate samples from the prior, run source network on x_p and new network on x_y,
# then adjust each layer's weights and biases to match the source's pre-ReLU statistics.
import numpy as np
from scipy.signal import correlate2d
import warnings
warnings.filterwarnings('ignore')

# Load source weights
W_src = {k: v for k, v in W.items() if not k.startswith('cam_')}
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']

H, W_img = 64, 64

# 1. Generate samples from the prior (white noise with variance sigma_p_sq)
sigma_p_sq = 1.0 / np.mean(np.sum(W_src['conv1_w'].reshape(32, -1)**2, axis=1))
print("sigma_p_sq:", sigma_p_sq)

np.random.seed(1234567)
N = 2000
x_p = np.random.randn(N, 3, H, W_img).astype(np.float64) * np.sqrt(sigma_p_sq)
p = x_p / 4.0 + 0.5
p = np.clip(p, 0, 1)

# Camera
def apply_blur_separable(ch, kernel):
    klen = len(kernel)
    pad = klen // 2
    ch_pad_h = np.pad(ch, ((pad, pad), (0, 0)), mode='reflect')
    out_h = np.zeros_like(ch)
    for i in range(H):
        out_h[i, :] = np.sum(ch_pad_h[i:i+klen, :] * kernel[:, None], axis=0)
    ch_pad_w = np.pad(out_h, ((0, 0), (pad, pad)), mode='reflect')
    out = np.zeros_like(ch)
    for j in range(W_img):
        out[:, j] = np.sum(ch_pad_w[:, j:j+klen] * kernel[None, :], axis=1)
    return out

def camera_process(p_batch):
    N = p_batch.shape[0]
    y = np.empty_like(p_batch)
    for i in range(N):
        b = np.empty_like(p_batch[i])
        for c in range(3):
            b[c] = apply_blur_separable(p_batch[i, c], cam_blur)
        b_flat = b.reshape(3, -1)
        u_flat = 0.5 + cam_gain * (cam_mix @ (b_flat - 0.5))
        u = u_flat.reshape(3, H, W_img)
        v = np.clip(u, 0, 1)
        y[i] = 0.5 * (2 * v) ** cam_gamma.reshape(3, 1, 1)
    return y

x_y = camera_process(p)  # camera images in [0,1]
x_y_std = (x_y - 0.5) / 0.25  # standardized camera input

# 2. Define forward pass functions for source network
def conv2d_layer(x, w, b, stride, padding):
    # x: (N, C, H, W), w: (O, C, kH, kW), b: (O,)
    N, C, H_in, W_in = x.shape
    O, _, kH, kW = w.shape
    pH, pW = padding
    x_pad = np.pad(x, ((0,0), (0,0), (pH, pH), (pW, pW)), mode='constant', constant_values=0)
    H_out = (H_in + 2*pH - kH) // stride + 1
    W_out = (W_in + 2*pW - kW) // stride + 1
    out = np.zeros((N, O, H_out, W_out))
    for n in range(N):
        for o in range(O):
            for c in range(C):
                corr = correlate2d(x_pad[n, c], w[o, c], mode='valid')
                out[n, o] += corr[::stride, ::stride]
    out += b[None, :, None, None]
    return out

def conv2d_layer_group(x, w, b, stride, padding, groups):
    # w: (O, C_per_group, kH, kW)
    N, C, H_in, W_in = x.shape
    O, C_per_group, kH, kW = w.shape
    pH, pW = padding
    C_group = C // groups  # input channels per group
    O_group = O // groups
    x_pad = np.pad(x, ((0,0), (0,0), (pH, pH), (pW, pW)), mode='constant', constant_values=0)
    H_out = (H_in + 2*pH - kH) // stride + 1
    W_out = (W_in + 2*pW - kW) // stride + 1
    out = np.zeros((N, O, H_out, W_out))
    for n in range(N):
        for g in range(groups):
            for o in range(O_group):
                oo = g * O_group + o
                for c in range(C_group):
                    cc = g * C_group + c
                    corr = correlate2d(x_pad[n, cc], w[oo, c], mode='valid')
                    out[n, oo] += corr[::stride, ::stride]
    out += b[None, :, None, None]
    return out

def relu(x):
    return np.maximum(x, 0)

def source_forward(x, W_dict):
    # x: (N, 3, 64, 64)
    # conv1
    out1 = conv2d_layer(x, W_dict['conv1_w'], W_dict['conv1_b'], stride=2, padding=(1,2))
    act1 = relu(out1)
    # conv2
    out2 = conv2d_layer(act1, W_dict['conv2_w'], W_dict['conv2_b'], stride=2, padding=(2,1))
    act2 = relu(out2)
    # conv3 (dilation 2, padding 2)
    # For dilation, we can implement by adjusting the kernel? Actually, dilation means the kernel elements are spaced out. We'll implement by inserting zeros into the kernel and using regular conv with padding 2? Padding 2 with dilation 2 means effective padding? The architecture says: conv3 64->96 kernel 3x3 dilation 2 padding 2. That means the kernel covers 5x5 area with zeros in between. We can implement by using a 5x5 kernel with zeros, or by using scipy's correlate2d with origin? Let's just do it manually with loops for correctness, but that's slow. Since we have N=2000 and 8x8 output, it's manageable.
    # Actually, let's implement a general conv2d with dilation.
    # We'll write a simple nested loop for this layer only, because dilation is tricky.
    # But for speed, we can approximate by using a 5x5 kernel with zeros? No, dilation 2 on 3x3 kernel gives a 5x5 effective kernel with zeros between elements. Padding 2 on input means the input is padded by 2 on each side. Then the output size should be: (16 + 2*2 - (3-1)*2 - 1)/1 + 1? Formula: out = (H + 2*p - (k-1)*d - 1)/1 + 1. H=16, p=2, k=3, d=2 => (16+4-4-1)/1+1 = 16? Actually, with dilation 2, the receptive field is 5x5 but the kernel is 3x3. The output size should be same as input if padding='same'? The description says padding 2, then 2x2 max-pool, resulting in 8x8. So conv3 output should be 16x16, then max-pool to 8x8. So padding 2 with dilation 2 on 16x16 input gives 16x16 output.
    # We'll implement it by extracting patches with stride 1 and dilation.
    N, C, H, W = act2.shape
    O, C, kH, kW = W_dict['conv3_w'].shape
    pH = 2; pW = 2
    x_pad = np.pad(act2, ((0,0), (0,0), (pH, pH), (pW, pW)), mode='constant', constant_values=0)
    out3 = np.zeros((N, O, H, W))
    w = W_dict['conv3_w']
    b = W_dict['conv3_b']
    for n in range(N):
        for o in range(O):
            for i in range(H):
                for j in range(W):
                    val = 0.0
                    for c in range(C):
                        for ki in range(kH):
                            for kj in range(kW):
                                ii = i + ki*2  # dilation 2
                                jj = j + kj*2
                                if ii < x_pad.shape[2] and jj < x_pad.shape[3]:
                                    val += x_pad[n, c, ii, jj] * w[o, c, ki, kj]
                    out3[n, o, i, j] = val + b[o]
    act3 = relu(out3)
    # 2x2 max-pool
    out3_pool = np.zeros((N, O, H//2, W//2))
    for n in range(N):
        for o in range(O):
            for i in range(0, H, 2):
                for j in range(0, W, 2):
                    out3_pool[n, o, i//2, j//2] = np.max(act3[n, o, i:i+2, j:j+2])
    act3_pool = out3_pool  # no relu after pool? The arch says relu before pool.
    # conv4 residual block
    # conv4: 96->96, 3x3, padding 1, groups 4. x -> relu(x + conv4(x))
    # Input: act3_pool (N, 96, 8, 8)
    x_in = act3_pool
    out4 = conv2d_layer_group(x_in, W_dict['conv4_w'], W_dict['conv4_b'], stride=1, padding=(1,1), groups=4)
    out4 = x_in + out4
    act4 = relu(out4)
    # conv5: 96->128, kernel 1x7, padding (0,3), stride 1
    out5 = conv2d_layer(act4, W_dict['conv5_w'], W_dict['conv5_b'], stride=1, padding=(0,3))
    act5 = relu(out5)
    # conv6: 128->128, kernel 7x1, padding (3,0), stride 1
    out6 = conv2d_layer(act5, W_dict['conv6_w'], W_dict['conv6_b'], stride=1, padding=(3,0))
    act6 = relu(out6)  # f [N, 128, 8, 8]
    # Attention pooling
    f = act6.reshape(N, 128, -1)  # (N, 128, 64)
    attn_q = W_dict['attn_q']  # (128,)
    # a = softmax_q(attn_q . f_q)
    # compute scores
    scores = np.tensordot(f, attn_q, axes=([1], [0]))  # (N, 64)
    # softmax over positions
    a = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    a = a / np.sum(a, axis=1, keepdims=True)
    # g = sum_q a_q f_q
    g = np.sum(f * a[:, None, :], axis=2)  # (N, 128)
    # fc1
    h = relu(g @ W_dict['fc1_w'].T + W_dict['fc1_b'])
    # fc2
    logits = h @ W_dict['fc2_w'].T + W_dict['fc2_b']
    return logits, (out1, out2, out3, out4, out5, out6)  # return pre-ReLU outputs for statistics

# 3. Run source network on x_p to get target statistics
print("Running source network on original images...")
_, src_pre = source_forward(x_p, W_src)
# src_pre contains (out1, out2, out3, out4, out5, out6) pre-ReLU
# Compute mean and std per channel for each
src_stats = {}
layer_names = ['conv1', 'conv2', 'conv3', 'conv4', 'conv5', 'conv6']
for i, name in enumerate(layer_names):
    out = src_pre[i]
    # out shape: (N, C, H, W)
    mu = np.mean(out, axis=(0,2,3))
    std = np.std(out, axis=(0,2,3))
    src_stats[name] = {'mu': mu, 'std': std}
    print(f"Source {name}: mu mean={mu.mean():.4f}, std mean={std.mean():.4f}")

# 4. Now iterate layers to adapt
new_W = {k: v.copy() for k, v in W_src.items()}
# We'll need to forward pass through the adapted network to get statistics for each layer.
# Since adapting earlier layers changes later inputs, we do it sequentially with a forward pass after each adaptation.

def forward_adapted(x, W_dict, up_to_layer):
    # Forward pass through the adapted network up to up_to_layer (inclusive).
    # Returns the pre-ReLU outputs for each layer up to up_to_layer, and the final activations.
    # x: (N, 3, 64, 64)
    pre_outs = []
    act = x
    # conv1
    out1 = conv2d_layer(act, W_dict['conv1_w'], W_dict['conv1_b'], stride=2, padding=(1,2))
    pre_outs.append(out1)
    if up_to_layer == 0: return pre_outs, relu(out1)
    act = relu(out1)
    # conv2
    out2 = conv2d_layer(act, W_dict['conv2_w'], W_dict['conv2_b'], stride=2, padding=(2,1))
    pre_outs.append(out2)
    if up_to_layer == 1: return pre_outs, relu(out2)
    act = relu(out2)
    # conv3
    N, C, H, W = act.shape
    O, _, kH, kW = W_dict['conv3_w'].shape
    pH, pW = 2, 2
    x_pad = np.pad(act, ((0,0), (0,0), (pH, pH), (pW, pW)), mode='constant', constant_values=0)
    out3 = np.zeros((N, O, H, W))
    w = W_dict['conv3_w']
    b = W_dict['conv3_b']
    for n in range(N):
        for o in range(O):
            for i in range(H):
                for j in range(W):
                    val = 0.0
                    for c in range(C):
                        for ki in range(kH):
                            for kj in range(kW):
                                ii = i + ki*2
                                jj = j + kj*2
                                if ii < x_pad.shape[2] and jj < x_pad.shape[3]:
                                    val += x_pad[n, c, ii, jj] * w[o, c, ki, kj]
                    out3[n, o, i, j] = val + b[o]
    pre_outs.append(out3)
    if up_to_layer == 2: return pre_outs, relu(out3)
    act3 = relu(out3)
    # max pool
    out3_pool = np.zeros((N, O, H//2, W//2))
    for n in range(N):
        for o in range(O):
            for i in range(0, H, 2):
                for j in range(0, W, 2):
                    out3_pool[n, o, i//2, j//2] = np.max(act3[n, o, i:i+2, j:j+2])
    act = out3_pool
    # conv4
    out4 = conv2d_layer_group(act, W_dict['conv4_w'], W_dict['conv4_b'], stride=1, padding=(1,1), groups=4)
    out4 = act + out4
    pre_outs.append(out4)
    if up_to_layer == 3: return pre_outs, relu(out4)
    act = relu(out4)
    # conv5
    out5 = conv2d_layer(act, W_dict['conv5_w'], W_dict['conv5_b'], stride=1, padding=(0,3))
    pre_outs.append(out5)
    if up_to_layer == 4: return pre_outs, relu(out5)
    act = relu(out5)
    # conv6
    out6 = conv2d_layer(act, W_dict['conv6_w'], W_dict['conv6_b'], stride=1, padding=(3,0))
    pre_outs.append(out6)
    if up_to_layer == 5: return pre_outs, relu(out6)
    return pre_outs, relu(out6)

# For each layer, adapt weights
print("\nAdapting layers...")
for layer_idx, name in enumerate(layer_names):
    print(f"Adapting {name}...")
    # Forward pass on x_y_std up to previous layer, to get input to this layer
    if layer_idx == 0:
        inp = x_y_std
    else:
        _, inp = forward_adapted(x_y_std, new_W, up_to_layer=layer_idx-1)
    
    # Compute current output statistics for this layer using the new weights
    if layer_idx == 0:
        curr_out = conv2d_layer(inp, new_W['conv1_w'], new_W['conv1_b'], stride=2, padding=(1,2))
    elif layer_idx == 1:
        curr_out = conv2d_layer(inp, new_W['conv2_w'], new_W['conv2_b'], stride=2, padding=(2,1))
    elif layer_idx == 2:
        # conv3
        N, C, H, W = inp.shape
        O, _, kH, kW = new_W['conv3_w'].shape
        pH, pW = 2, 2
        x_pad = np.pad(inp, ((0,0), (0,0), (pH, pH), (pW, pW)), mode='constant', constant_values=0)
        curr_out = np.zeros((N, O, H, W))
        w = new_W['conv3_w']
        b = new_W['conv3_b']
        for n in range(N):
            for o in range(O):
                for i in range(H):
                    for j in range(W):
                        val = 0.0
                        for c in range(C):
                            for ki in range(kH):
                                for kj in range(kW):
                                    ii = i + ki*2
                                    jj = j + kj*2
                                    if ii < x_pad.shape[2] and jj < x_pad.shape[3]:
                                        val += x_pad[n, c, ii, jj] * w[o, c, ki, kj]
                        curr_out[n, o, i, j] = val + b[o]
    elif layer_idx == 3:
        curr_out = conv2d_layer_group(inp, new_W['conv4_w'], new_W['conv4_b'], stride=1, padding=(1,1), groups=4)
        # residual: the output before ReLU is inp + conv4(inp)
        curr_out = inp + curr_out
    elif layer_idx == 4:
        curr_out = conv2d_layer(inp, new_W['conv5_w'], new_W['conv5_b'], stride=1, padding=(0,3))
    elif layer_idx == 5:
        curr_out = conv2d_layer(inp, new_W['conv6_w'], new_W['conv6_b'], stride=1, padding=(3,0))
    
    # Compute current mu and std
    mu_curr = np.mean(curr_out, axis=(0,2,3))
    std_curr = np.std(curr_out, axis=(0,2,3)) + 1e-8
    mu_tgt = src_stats[name]['mu']
    std_tgt = src_stats[name]['std']
    
    # Compute alpha and beta
    alpha = std_tgt / std_curr
    beta = mu_tgt - alpha * mu_curr
    
    # Update weights and biases
    if name == 'conv1':
        new_W['conv1_w'] = new_W['conv1_w'] * alpha[None, :, None, None]
        new_W['conv1_b'] = alpha * new_W['conv1_b'] + beta
    elif name == 'conv2':
        new_W['conv2_w'] = new_W['conv2_w'] * alpha[None, :, None, None]
        new_W['conv2_b'] = alpha * new_W['conv2_b'] + beta
    elif name == 'conv3':
        new_W['conv3_w'] = new_W['conv3_w'] * alpha[None, :, None, None]
        new_W['conv3_b'] = alpha * new_W['conv3_b'] + beta
    elif name == 'conv4':
        # For residual block: out = x + conv4(x). We want to scale and shift the sum before ReLU.
        # If we scale conv4 weights by alpha, and adjust bias, the sum will be scaled by alpha? Not exactly, because x is not scaled.
        # The output is x + conv4(x). To apply alpha and beta to the whole sum, we need: alpha*(x + conv4(x)) + beta = alpha*x + alpha*conv4(x) + beta.
        # This is not easily absorbable into conv4 alone. We would need to scale the residual connection as well, which we can't because it's identity.
        # However, we can approximate by only scaling conv4 and adjusting its bias, ignoring the identity? Actually, the identity part x is the input, which we cannot change. To properly scale the sum, we could scale the input to the residual block? But the input comes from previous layer. A common trick is to scale the output of the block after ReLU? No, we want to match pre-ReLU statistics.
        # Let's instead treat the whole block output as out = x + conv4(x). We can compute mu_curr and std_curr for this out. We want to apply alpha and beta to out. But we can only modify conv4_w and conv4_b. We can set new_out = alpha*(x + conv4(x)) + beta = alpha*x + alpha*conv4(x) + beta. To achieve this, we would need to multiply x by alpha, which means we need to modify the previous layer's output scaling. That's possible if we propagate the scaling backwards. But for simplicity, we can just adjust conv4 such that the mean and variance of the sum match the target, by solving for new conv4_w and conv4_b. Since x is fixed (from previous layer), we can't change its scale. So we can only change conv4 to shift the distribution. This is a limitation. We'll just apply alpha to conv4_w and adjust bias, and hope the residual connection doesn't break things too much. Actually, we can also scale the output of the previous layer? But that would require changing conv3. We can incorporate the scaling into conv3's output? Since we already set conv3's statistics, we shouldn't change it. Let's skip the residual block adaptation for now and keep it as source weights. It might be okay.
        pass  # skip conv4 adaptation for now
    elif name == 'conv5':
        new_W['conv5_w'] = new_W['conv5_w'] * alpha[None, :, None, None]
        new_W['conv5_b'] = alpha * new_W['conv5_b'] + beta
    elif name == 'conv6':
        new_W['conv6_w'] = new_W['conv6_w'] * alpha[None, :, None, None]
        new_W['conv6_b'] = alpha * new_W['conv6_b'] + beta
    
    print(f"  alpha mean: {alpha.mean():.4f}, beta mean: {beta.mean():.4f}")

# After adapting all layers, we also need to adapt fc1 and fc2? The attention pooling and fc layers also have BN? There is no BN mentioned for fc layers, only dropout. So they were trained without BN. But the input to fc1 (g) is the attention-pooled features. We should also match the statistics of g and h to the source network. We can do similar adaptation for fc1 and fc2.

# Let's compute source fc1 input (g) and fc2 input (h) statistics by running source forward.
# We already have the full forward pass? We didn't save g and h. Let's run source forward again and save them.
def source_forward_full(x, W_dict):
    # returns logits and intermediate activations
    out1 = conv2d_layer(x, W_dict['conv1_w'], W_dict['conv1_b'], stride=2, padding=(1,2))
    act1 = relu(out1)
    out2 = conv2d_layer(act1, W_dict['conv2_w'], W_dict['conv2_b'], stride=2, padding=(2,1))
    act2 = relu(out2)
    N, C, H, W = act2.shape
    O, _, kH, kW = W_dict['conv3_w'].shape
    pH, pW = 2, 2
    x_pad = np.pad(act2, ((0,0), (0,0), (pH, pH), (pW, pW)), mode='constant', constant_values=0)
    out3 = np.zeros((N, O, H, W))
    w = W_dict['conv3_w']; b = W_dict['conv3_b']
    for n in range(N):
        for o in range(O):
            for i in range(H):
                for j in range(W):
                    val = 0.0
                    for c in range(C):
                        for ki in range(kH):
                            for kj in range(kW):
                                ii = i + ki*2; jj = j + kj*2
                                if ii < x_pad.shape[2] and jj < x_pad.shape[3]:
                                    val += x_pad[n, c, ii, jj] * w[o, c, ki, kj]
                    out3[n, o, i, j] = val + b[o]
    act3 = relu(out3)
    out3_pool = np.zeros((N, O, H//2, W//2))
    for n in range(N):
        for o in range(O):
            for i in range(0, H, 2):
                for j in range(0, W, 2):
                    out3_pool[n, o, i//2, j//2] = np.max(act3[n, o, i:i+2, j:j+2])
    x_in = out3_pool
    out4 = conv2d_layer_group(x_in, W_dict['conv4_w'], W_dict['conv4_b'], stride=1, padding=(1,1), groups=4)
    out4 = x_in + out4
    act4 = relu(out4)
    out5 = conv2d_layer(act4, W_dict['conv5_w'], W_dict['conv5_b'], stride=1, padding=(0,3))
    act5 = relu(out5)
    out6 = conv2d_layer(act5, W_dict['conv6_w'], W_dict['conv6_b'], stride=1, padding=(3,0))
    act6 = relu(out6)
    f = act6.reshape(N, 128, -1)
    scores = np.tensordot(f, W_dict['attn_q'], axes=([1], [0]))
    a = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    a = a / np.sum(a, axis=1, keepdims=True)
    g = np.sum(f * a[:, None, :], axis=2)
    h = relu(g @ W_dict['fc1_w'].T + W_dict['fc1_b'])
    logits = h @ W_dict['fc2_w'].T + W_dict['fc2_b']
    return logits, g, h

_, g_src, h_src = source_forward_full(x_p, W_src)
# Compute statistics for g and h
mu_g_src = np.mean(g_src, axis=0)
std_g_src = np.std(g_src, axis=0)
mu_h_src = np.mean(h_src, axis=0)
std_h_src = np.std(h_src, axis=0)

# Now run adapted network on x_y_std to get current g and h
def adapted_forward_full(x, W_dict):
    out1 = conv2d_layer(x, W_dict['conv1_w'], W_dict['conv1_b'], stride=2, padding=(1,2))
    act1 = relu(out1)
    out2 = conv2d_layer(act1, W_dict['conv2_w'], W_dict['conv2_b'], stride=2, padding=(2,1))
    act2 = relu(out2)
    N, C, H, W = act2.shape
    O, _, kH, kW = W_dict['conv3_w'].shape
    pH, pW = 2, 2
    x_pad = np.pad(act2, ((0,0), (0,0), (pH, pH), (pW, pW)), mode='constant', constant_values=0)
    out3 = np.zeros((N, O, H, W))
    w = W_dict['conv3_w']; b = W_dict['conv3_b']
    for n in range(N):
        for o in range(O):
            for i in range(H):
                for j in range(W):
                    val = 0.0
                    for c in range(C):
                        for ki in range(kH):
                            for kj in range(kW):
                                ii = i + ki*2; jj = j + kj*2
                                if ii < x_pad.shape[2] and jj < x_pad.shape[3]:
                                    val += x_pad[n, c, ii, jj] * w[o, c, ki, kj]
                    out3[n, o, i, j] = val + b[o]
    act3 = relu(out3)
    out3_pool = np.zeros((N, O, H//2, W//2))
    for n in range(N):
        for o in range(O):
            for i in range(0, H, 2):
                for j in range(0, W, 2):
                    out3_pool[n, o, i//2, j//2] = np.max(act3[n, o, i:i+2, j:j+2])
    x_in = out3_pool
    out4 = conv2d_layer_group(x_in, W_dict['conv4_w'], W_dict['conv4_b'], stride=1, padding=(1,1), groups=4)
    out4 = x_in + out4
    act4 = relu(out4)
    out5 = conv2d_layer(act4, W_dict['conv5_w'], W_dict['conv5_b'], stride=1, padding=(0,3))
    act5 = relu(out5)
    out6 = conv2d_layer(act5, W_dict['conv6_w'], W_dict['conv6_b'], stride=1, padding=(3,0))
    act6 = relu(out6)
    f = act6.reshape(N, 128, -1)
    scores = np.tensordot(f, W_dict['attn_q'], axes=([1], [0]))
    a = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    a = a / np.sum(a, axis=1, keepdims=True)
    g = np.sum(f * a[:, None, :], axis=2)
    h = relu(g @ W_dict['fc1_w'].T + W_dict['fc1_b'])
    logits = h @ W_dict['fc2_w'].T + W_dict['fc2_b']
    return logits, g, h

logits_new, g_new, h_new = adapted_forward_full(x_y_std, new_W)
# Adapt fc1
mu_g_curr = np.mean(g_new, axis=0)
std_g_curr = np.std(g_new, axis=0) + 1e-8
alpha_fc1 = std_g_src / std_g_curr
beta_fc1 = mu_g_src - alpha_fc1 * mu_g_curr
new_W['fc1_w'] = new_W['fc1_w'] * alpha_fc1[None, :]
new_W['fc1_b'] = alpha_fc1 * new_W['fc1_b'] + beta_fc1
print("Adapted fc1")

# Adapt fc2? Actually, we want the final logits to match the source logits. We can adapt fc2 similarly.
# But we need target statistics for fc2 input (h). We already have mu_h_src, std_h_src.
# After adapting fc1, we should recompute h_new.
logits_new, g_new, h_new = adapted_forward_full(x_y_std, new_W)
mu_h_curr = np.mean(h_new, axis=0)
std_h_curr = np.std(h_new, axis=0) + 1e-8
alpha_fc2 = std_h_src / std_h_curr
beta_fc2 = mu_h_src - alpha_fc2 * mu_h_curr
new_W['fc2_w'] = new_W['fc2_w'] * alpha_fc2[None, :]
new_W['fc2_b'] = alpha_fc2 * new_W['fc2_b'] + beta_fc2
print("Adapted fc2")

# Save candidate
np.savez('/work/answer_adapt.npz', **new_W)
print("Saved adapted candidate.")
