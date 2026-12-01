# WHY: Compute the linearized input sensitivity for each output unit by backpropagating through the network (ignoring ReLU, maxpool->avgpool, attention->avg).
import numpy as np
import time

# Load weights
conv1_w = W['conv1_w']  # (32,3,3,5)
conv2_w = W['conv2_w']  # (64,32,5,3)
conv3_w = W['conv3_w']  # (96,64,3,3)
conv4_w = W['conv4_w']  # (96,24,3,3)
conv5_w = W['conv5_w']  # (128,96,1,7)
conv6_w = W['conv6_w']  # (128,128,7,1)
fc1_w = W['fc1_w']      # (128,128)
fc2_w = W['fc2_w']      # (12,128)

def transposed_conv2d(grad_out, weight, stride, padding, dilation=1, groups=1):
    """
    Compute the gradient w.r.t. input of a convolution.
    grad_out: (out_ch, H_out, W_out)
    weight: (out_ch, in_ch_per_group, kH, kW)
    Returns: (in_ch, H_in, W_in)
    """
    out_ch, in_ch_per_group, kH, kW = weight.shape
    in_ch = in_ch_per_group * groups
    out_ch_per_group = out_ch // groups
    H_out, W_out = grad_out.shape[1], grad_out.shape[2]
    
    # Compute H_in, W_in from known architecture or from formula
    # We'll pass H_in, W_in explicitly later. For now, compute using formula:
    # H_in = (H_out - 1) * stride - 2 * padding + dilation * (kH - 1) + 1
    if isinstance(padding, int):
        padH = padW = padding
    else:
        padH, padW = padding
    H_in = (H_out - 1) * stride - 2 * padH + dilation * (kH - 1) + 1
    W_in = (W_out - 1) * stride - 2 * padW + dilation * (kW - 1) + 1
    
    grad_in = np.zeros((in_ch, H_in, W_in), dtype=np.float64)
    
    # Iterate over output positions
    for g in range(groups):
        out_start = g * out_ch_per_group
        in_start = g * in_ch_per_group
        for i in range(out_ch_per_group):
            out_idx = out_start + i
            for j in range(in_ch_per_group):
                in_idx = in_start + j
                w = weight[out_idx, j]  # (kH, kW)
                # For transposed convolution, we use the flipped kernel
                w_flipped = w[::-1, ::-1]  # equivalent to np.rot90(w,2)
                grad_out_ch = grad_out[out_idx]
                for h_out in range(H_out):
                    for w_out in range(W_out):
                        val = grad_out_ch[h_out, w_out]
                        if val != 0:
                            h_in_start = h_out * stride - padH
                            w_in_start = w_out * stride - padW
                            for kh in range(kH):
                                for kw in range(kW):
                                    h_in = h_in_start + kh * dilation
                                    w_in = w_in_start + kw * dilation
                                    if 0 <= h_in < H_in and 0 <= w_in < W_in:
                                        grad_in[in_idx, h_in, w_in] += val * w_flipped[kh, kw]
    return grad_in

# Compute input sensitivity for each unit
sensitivities = []
for u in range(12):
    # Start gradient at logits
    grad_logits = np.zeros(12)
    grad_logits[u] = 1.0
    
    # fc2: logits = fc2_w @ h + fc2_b  -> grad_h = fc2_w.T @ grad_logits
    grad_h = fc2_w.T @ grad_logits  # (128,)
    # fc1: h = fc1_w @ g + fc1_b (linearized, ignore ReLU) -> grad_g = fc1_w.T @ grad_h
    grad_g = fc1_w.T @ grad_h  # (128,)
    # Attention: g = mean over spatial of f -> grad_f = grad_g / (H*W) broadcasted
    grad_f = np.tile(grad_g.reshape(128,1,1)/64, (1,8,8))  # (128,8,8)
    
    # conv6: weight (128,128,7,1), stride=1, padding=(3,0)
    grad_c5 = transposed_conv2d(grad_f, conv6_w, stride=1, padding=(3,0), dilation=1, groups=1)  # (128,8,8)
    # conv5: weight (128,96,1,7), stride=1, padding=(0,3)
    grad_c4 = transposed_conv2d(grad_c5, conv5_w, stride=1, padding=(0,3), dilation=1, groups=1)  # (96,8,8)
    
    # conv4 residual: y = x + conv4(x). conv4 weight (96,24,3,3), groups=4, stride=1, padding=1.
    grad_conv4 = transposed_conv2d(grad_c4, conv4_w, stride=1, padding=1, dilation=1, groups=4)  # (96,8,8)
    grad_before_conv4 = grad_c4 + grad_conv4  # (96,8,8)
    
    # avgpool: (96,16,16) -> (96,8,8) with 2x2 avg. Backward: distribute each grad to 2x2 block equally.
    grad_after_c3 = np.zeros((96, 16, 16))
    for c in range(96):
        for i in range(8):
            for j in range(8):
                val = grad_before_conv4[c, i, j] / 4.0
                grad_after_c3[c, 2*i:2*i+2, 2*j:2*j+2] = val
    
    # conv3: weight (96,64,3,3), dilation=2, padding=2, stride=1
    grad_c2 = transposed_conv2d(grad_after_c3, conv3_w, stride=1, padding=2, dilation=2, groups=1)  # (64,16,16)
    
    # conv2: weight (64,32,5,3), stride=2, padding=(2,1)
    grad_c1 = transposed_conv2d(grad_c2, conv2_w, stride=2, padding=(2,1), dilation=1, groups=1)  # (32,32,32)
    
    # conv1: weight (32,3,3,5), stride=2, padding=(1,2)
    grad_input = transposed_conv2d(grad_c1, conv1_w, stride=2, padding=(1,2), dilation=1, groups=1)  # (3,64,64)
    
    sensitivities.append(grad_input.flatten())
    print(f"Unit {u} done")

sensitivities = np.array(sensitivities)  # (12, 12288)
print("Sensitivity matrix shape:", sensitivities.shape)
np.save('/work/sensitivities.npy', sensitivities)
