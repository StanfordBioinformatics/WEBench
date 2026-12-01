# WHY: Create targeted inputs to disambiguate within-group assignments for groups B, C, D. Run EXECUTE to get logits.
import numpy as np

def draw_cat(body_color, point_color=None, body_shape='round', ear_size='medium', spotted=False, white_paws=False, white_chin=False):
    img = np.zeros((3, 64, 64), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    bg = np.array([0.0, 0.0, 0.0])
    img[:] = bg[:, None, None]
    if body_shape == 'round':
        body_cy, body_cx, body_ry, body_rx = 38, 32, 18, 16
        head_cy, head_cx, head_r = 18, 32, 11
        ear_y, ear_x = 10, 10
    elif body_shape == 'sleek':
        body_cy, body_cx, body_ry, body_rx = 38, 32, 22, 12
        head_cy, head_cx, head_r = 18, 32, 9
        ear_y, ear_x = 10, 10
    else:
        body_cy, body_cx, body_ry, body_rx = 38, 32, 18, 14
        head_cy, head_cx, head_r = 18, 32, 10
        ear_y, ear_x = 10, 10
    if ear_size == 'small':
        ear_r = 4
    elif ear_size == 'large':
        ear_r = 6
    else:
        ear_r = 5
    head_color = point_color if point_color is not None else body_color
    ear_color = point_color if point_color is not None else body_color
    def ellipse(cy, cx, ry, rx, color):
        mask = ((yy-cy)**2 / ry**2 + (xx-cx)**2 / rx**2) < 1
        for ch in range(3):
            img[ch, mask] = color[ch]
    def circle(cy, cx, r, color):
        mask = ((yy-cy)**2 + (xx-cx)**2) < r**2
        for ch in range(3):
            img[ch, mask] = color[ch]
    def rect(y0, y1, x0, x1, color):
        mask = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
        for ch in range(3):
            img[ch, mask] = color[ch]
    ellipse(body_cy, body_cx, body_ry, body_rx, body_color)
    circle(head_cy, head_cx, head_r, head_color)
    circle(ear_y, head_cx - ear_x, ear_r, ear_color)
    circle(ear_y, head_cx + ear_x, ear_r, ear_color)
    if white_paws:
        rect(52, 62, 22, 30, white)
        rect(52, 62, 34, 42, white)
    if white_chin:
        circle(22, 32, 3, white)
    if spotted:
        np.random.seed(42)
        for _ in range(50):
            r = np.random.randint(25, 50)
            c = np.random.randint(12, 52)
            spot = ((yy-r)**2 + (xx-c)**2) < 2.5**2
            img[:, spot] = black[:, None]
    return img

def draw_dog(body_color, white_chest=False, black_mask=False, size='medium', ear_type='erect', texture=0.0):
    img = np.zeros((3, 64, 64), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    bg = np.array([0.0, 0.0, 0.0])
    img[:] = bg[:, None, None]
    if size == 'large':
        body_cy, body_cx, body_ry, body_rx = 36, 32, 22, 18
        head_cy, head_cx, head_r = 14, 32, 12
        ear_y, ear_x, ear_r = 6, 10, 6
        snout_cy, snout_cx, snout_ry, snout_rx = 18, 32, 5, 7
    elif size == 'small':
        body_cy, body_cx, body_ry, body_rx = 42, 32, 12, 10
        head_cy, head_cx, head_r = 24, 32, 7
        ear_y, ear_x, ear_r = 16, 8, 4
        snout_cy, snout_cx, snout_ry, snout_rx = 26, 32, 3, 4
    else:  # medium
        body_cy, body_cx, body_ry, body_rx = 38, 32, 16, 14
        head_cy, head_cx, head_r = 20, 32, 9
        ear_y, ear_x, ear_r = 12, 8, 5
        snout_cy, snout_cx, snout_ry, snout_rx = 24, 32, 4, 5
    def ellipse(cy, cx, ry, rx, color):
        mask = ((yy-cy)**2 / ry**2 + (xx-cx)**2 / rx**2) < 1
        for ch in range(3):
            img[ch, mask] = color[ch]
    def circle(cy, cx, r, color):
        mask = ((yy-cy)**2 + (xx-cx)**2) < r**2
        for ch in range(3):
            img[ch, mask] = color[ch]
    def rect(y0, y1, x0, x1, color):
        mask = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
        for ch in range(3):
            img[ch, mask] = color[ch]
    ellipse(body_cy, body_cx, body_ry, body_rx, body_color)
    circle(head_cy, head_cx, head_r, body_color)
    if ear_type == 'floppy':
        ear_cy = ear_y + 6
        ear_ry, ear_rx = 6, 5
        ellipse(ear_cy, head_cx - ear_x, ear_ry, ear_rx, body_color)
        ellipse(ear_cy, head_cx + ear_x, ear_ry, ear_rx, body_color)
    else:
        circle(ear_y, head_cx - ear_x, ear_r, body_color)
        circle(ear_y, head_cx + ear_x, ear_r, body_color)
    ellipse(snout_cy, snout_cx, snout_ry, snout_rx, body_color * 0.9)
    if white_chest:
        rect(30, 50, 24, 40, white)
    if black_mask:
        circle(10, 32, 7, black)
    if texture > 0:
        noise = np.random.randn(3,64,64).astype(np.float32) * texture
        img += noise
    return img

# Colors
white = np.array([2.0, 2.0, 2.0])
black = np.array([-2.0, -2.0, -2.0])
blue_gray = np.array([-0.4, -0.2, 0.1])
silver = np.array([0.6, 0.6, 0.7])
orange = np.array([1.0, -0.5, -1.5])
red_tan = np.array([0.8, -0.4, -1.2])
wheat = np.array([0.9, 0.3, -0.4])
liver = np.array([-0.1, -0.8, -1.4])
golden = np.array([0.6, -0.2, -1.4])
red = np.array([1.0, -1.0, -1.5])

inputs = []
# Group B cats: units 1,2,7 -> breeds BSH(1), RB(7), Mau(2)
# 0: BSH-like: round, blue-gray, small ears, no spots
inputs.append(draw_cat(blue_gray, body_shape='round', ear_size='small', spotted=False))
# 1: RB-like: sleek, blue-gray, large ears, no spots
inputs.append(draw_cat(blue_gray, body_shape='sleek', ear_size='large', spotted=False))
# 2: Mau-like: sleek, silver, large ears, spotted
inputs.append(draw_cat(silver, body_shape='sleek', ear_size='large', spotted=True))
# 3: BSH variant: round, blue-gray, small ears, no spots (slightly different shade)
inputs.append(draw_cat(blue_gray * 0.9, body_shape='round', ear_size='small', spotted=False))
# 4: RB variant: sleek, blue-gray, large ears, no spots
inputs.append(draw_cat(blue_gray * 1.1, body_shape='sleek', ear_size='large', spotted=False))
# 5: Mau variant: sleek, silver, large ears, more spots
inputs.append(draw_cat(silver, body_shape='sleek', ear_size='large', spotted=True))

# Group C dogs: units 9,10,11 -> breeds Pom(5), Shiba(8), Wheaten(11)
# 6: Pom-like: small, orange, erect ears, fluffy texture
inputs.append(draw_dog(orange, size='small', ear_type='erect', texture=0.3))
# 7: Shiba-like: medium, red_tan, erect ears, white chest
inputs.append(draw_dog(red_tan, size='medium', ear_type='erect', white_chest=True))
# 8: Wheaten-like: medium, wheat, floppy ears, no white chest, texture
inputs.append(draw_dog(wheat, size='medium', ear_type='floppy', texture=0.4))
# 9: Shiba variant: medium, red_tan, erect ears, no white chest
inputs.append(draw_dog(red_tan, size='medium', ear_type='erect', white_chest=False))
# 10: Wheaten variant: medium, wheat, erect ears, no white chest
inputs.append(draw_dog(wheat, size='medium', ear_type='erect', texture=0.2))
# 11: Pom variant: small, orange, floppy ears (unusual but for control)
inputs.append(draw_dog(orange, size='small', ear_type='floppy', texture=0.2))

# Group D large dogs: units 5 (GSP),6,8 -> breeds GSP(3), Leon(4), Staffie(10)
# 12: GSP-like: large, liver, floppy ears, white chest
inputs.append(draw_dog(liver, size='large', ear_type='floppy', white_chest=True))
# 13: Leon-like: large, golden, floppy ears, black mask
inputs.append(draw_dog(golden, size='large', ear_type='floppy', black_mask=True))
# 14: Staffie-like: medium, red, erect ears, white chest
inputs.append(draw_dog(red, size='medium', ear_type='erect', white_chest=True))
# 15: Staffie variant: medium, red, erect ears, no white chest
inputs.append(draw_dog(red, size='medium', ear_type='erect', white_chest=False))

inputs = np.stack(inputs, axis=0).reshape(16, -1)
np.save('/work/disambig2_inputs.npy', inputs)
print("Saved disambig2_inputs.npy")
