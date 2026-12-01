# WHY: Compute discriminative input directions for each unit by linearizing a one-vs-rest objective.
import numpy as np
from scipy.signal import convolve2d

# Re-use the conv_transpose function defined earlier (assume it's available in global scope? No, need to redefine)
def conv_transpose(grad_out, weight, in_shape, stride, padding, dilation, groups):
    out_ch, in_ch_per_group, kH, kW = weight.shape
    in_ch = in_shape[0]
    H_in, W_in = in_shape[1], in_shape[2]
    H_out, W_out = grad_out.shape[1], grad_out.shape[2]
    if isinstance(padding, int):
        padH = padW = padding
    else:
        padH, padW = padding
    out_ch_per_group = out_ch // groups
    in_ch_per_group_actual = in_ch // groups
    assert in_ch_per_group == in_ch_per_group_actual
    grad_in = np.zeros(in_shape, dtype=np.float64)
    for g in range(groups):
        out_start = g * out_ch_per_group
        in_start = g * in_ch_per_group
        for i in range(out_ch_per_group):
            out_idx = out_start + i
            grad_ch = grad_out[out_idx]
            if stride > 1:
                H_dil = (H_out - 1) * stride + 1
                W_dil = (W_out - 1) * stride + 1
                grad_dilated = np.zeros((H_dil, W_dil), dtype=np.float64)
                grad_dilated[::stride, ::stride] = grad_ch
            else:
                grad_dilated = grad_ch
                H_dil, W_dil = H_out, W_out
            pad_top = dilation * (kH - 1) - padH
            pad_bottom = pad_top
            pad_left = dilation * (kW - 1) - padW
            pad_right = pad_left
            if pad_top > 0 or pad_left > 0:
                grad_padded = np.pad(grad_dilated,
                                    ((max(0, pad_top), max(0, pad_bottom)),
                                     (max(0, pad_left), max(0, pad_right))),
                                    mode='constant')
            else:
                grad_padded = grad_dilated
                if pad_top < 0:
                    grad_padded = grad_padded[-pad_top:grad_padded.shape[0]+pad_top, :]
                if pad_left < 0:
                    grad_padded = grad_padded[:, -pad_left:grad_padded.shape[1]+pad_left]
            for j in range(in_ch_per_group):
                in_idx = in_start + j
                w = weight[out_idx, j]
                w_flipped = w[::-1, ::-1]
                res = convolve2d(grad_padded, w_flipped, mode='valid')
                H_res, W_res = res.shape
                if H_res < H_in:
                    res = np.pad(res, ((0, H_in - H_res), (0, W_in - W_res)), mode='constant')
                elif H_res > H_in:
                    res = res[:H_in, :W_in]
                grad_in[in_idx] += res
    return grad_in

# Load weights
conv1_w = W['conv1_w']
conv2_w = W['conv2_w']
conv3_w = W['conv3_w']
conv4_w = W['conv4_w']
conv5_w = W['conv5_w']
conv6_w = W['conv6_w']
fc1_w = W['fc1_w']
fc2_w = W['fc2_w']

# For each unit u, set grad_logits: +1 for u, -1/11 for others
disc_prototypes = []
for u in range(12):
    grad_logits = np.full(12, -1.0/11.0, dtype=np.float64)
    grad_logits[u] = 1.0
    # Backprop
    grad_h = fc2_w.T @ grad_logits  # (128,)
    grad_g = fc1_w.T @ grad_h  # (128,)
    grad_f = np.tile(grad_g.reshape(128,1,1)/64, (1,8,8))  # (128,8,8)
    grad_x5 = conv_transpose(grad_f, conv6_w, in_shape=(128,8,8), stride=1, padding=(3,0), dilation=1, groups=1)
    grad_x4 = conv_transpose(grad_x5, conv5_w, in_shape=(96,8,8), stride=1, padding=(0,3), dilation=1, groups=1)
    # conv4 residual backward: grad_before_conv4 = grad_x4 + conv4_backward(grad_x4)
    grad_conv4 = conv_transpose(grad_x4, conv4_w, in_shape=(96,8,8), stride=1, padding=1, dilation=1, groups=4)
    grad_before_conv4 = grad_x4 + grad_conv4  # (96,8,8)
    # avgpool backward
    grad_after_c3 = np.zeros((96, 16, 16))
    for c in range(96):
        for i in range(8):
            for j in range(8):
                val = grad_before_conv4[c, i, j] / 4.0
                grad_after_c3[c, 2*i:2*i+2, 2*j:2*j+2] = val
    grad_c2 = conv_transpose(grad_after_c3, conv3_w, in_shape=(64,16,16), stride=1, padding=2, dilation=2, groups=1)
    grad_c1 = conv_transpose(grad_c2, conv2_w, in_shape=(32,32,32), stride=2, padding=(2,1), dilation=1, groups=1)
    grad_input = conv_transpose(grad_c1, conv1_w, in_shape=(3,64,64), stride=2, padding=(1,2), dilation=1, groups=1)
    disc_prototypes.append(grad_input.flatten())
    print(f"Unit {u} done")

disc_prototypes = np.array(disc_prototypes)  # (12, 12288)
# Normalize to max abs = 1 for each
for u in range(12):
    max_abs = np.max(np.abs(disc_prototypes[u]))
    if max_abs > 0:
        disc_prototypes[u] /= max_abs
np.save('/work/disc_prototypes.npy', disc_prototypes)
print("Discriminative prototypes shape:", disc_prototypes.shape)
