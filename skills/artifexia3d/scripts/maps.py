"""ArtIfexia3D texture estimates from an 8-bit sRGB swatch."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy import ndimage as nd
from PIL import Image, ImageDraw, ImageOps


def unit(x):
    return (x - x.min()) / max(float(np.ptp(x)), 1e-6)


def lightness(rgb):
    x = np.asarray(rgb, dtype=np.float32) / 255
    linear = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055)**2.4)
    y = linear @ np.array([.2126, .7152, .0722], dtype=np.float32)
    return np.where(y > .008856, 116*np.cbrt(y)-16, 903.3*y)


def normal(h, detail, strength):
    smooth, diff = {
        'fine': ([3, 10, 3], [-1, 0, 1]),
        'balanced': ([1, 2, 1], [-1, 0, 1]),
        'chunky': ([1, 6, 15, 20, 15, 6, 1], [-1, -4, -5, 0, 5, 4, 1])
    }[detail]
    kernel = np.outer(smooth, diff)
    kernel = kernel / (kernel * np.arange(len(diff))).sum()
    dx, dy = (nd.correlate(h, k, mode='mirror') * strength for k in (kernel, kernel.T))
    v = np.stack([-dx, dy, np.ones_like(h)], axis=-1)
    return .5 + .5*v/np.linalg.norm(v, axis=-1, keepdims=True)


def png(x):
    return Image.fromarray(np.rint(255*np.clip(x, 0, 1)).astype('uint8'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--workflow', choices=['core','openpbr'], default='core')
    p.add_argument('--material', choices=['dielectric','metal'], default='dielectric')
    p.add_argument('--detail', choices=['auto','fine','balanced','chunky'], default='auto')
    p.add_argument('--strength', type=float, default=3.)
    p.add_argument('--roughness', type=float, default=.5)
    p.add_argument('--invert', action='store_true')
    a = p.parse_args()
    if not (0 <= a.roughness <= 1 and 0 <= a.strength <= 100):
        p.error('Use roughness 0..1 and strength 0..100')
    with Image.open(a.source) as src:
        if src.format not in ('PNG','JPEG') or src.mode not in ('RGB','RGBA','L','LA','P'):
            p.error('Supply an 8-bit sRGB PNG or JPEG')
        rgba = ImageOps.exif_transpose(src).convert('RGBA')
    rgb = rgba.convert('RGB')
    alpha = rgba.getchannel('A')
    h = unit(lightness(rgb))
    if a.invert:
        h = 1-h
    detail = a.detail
    if detail == 'auto':
        score = np.mean(np.abs(nd.laplace(h)))
        detail = 'fine' if score > .22 else 'chunky' if 0 < score < .025 else 'balanced'
    blur = nd.gaussian_filter(h, 2)
    rough = np.clip(a.roughness + .3*(blur.mean()-blur), 0, 1)
    ao = 1-np.maximum(blur-h, 0)
    metal = np.full_like(h, float(a.material == 'metal'))
    maps = {'base_color': rgb, 'normal': png(normal(h,detail,a.strength)),
            'height': png(h), 'roughness': png(rough), 'metalness': png(metal),
            'ao': png(ao), 'orm': png(np.stack([ao,rough,metal],axis=-1))}
    if alpha.getextrema()[0] < 255:
        maps['opacity'] = alpha
    if a.workflow == 'openpbr':
        maps.update(coat_weight=png(blur), fuzz_weight=png(1-blur),
                    specular_roughness=maps['roughness'], base_metalness=maps['metalness'],
                    geometry_normal=maps['normal'], carved_mask=png(h < .25),
                    anisotropy_mask=png(unit(np.abs(nd.sobel(nd.sobel(h,0),1)))))
    a.out.mkdir(parents=True, exist_ok=False)
    stem = a.source.stem
    grid = Image.new('RGB',(720,220*((len(maps)+2)//3)), '#17191e')
    draw = ImageDraw.Draw(grid)
    with ZipFile(a.out / (stem+'_maps.zip'), 'w') as z:
        for i,(key,im) in enumerate(maps.items()):
            path = a.out / (stem+'_'+key+'.png')
            im.save(path)
            z.write(path, path.name)
            thumb = ImageOps.contain(im,(228,184))
            x,y = i%3*240,i//3*220
            grid.paste(thumb,(x+120-thumb.width//2,y+96-thumb.height//2))
            draw.text((x+8,y+194),key,fill='white')
        grid.save(a.out / 'preview.png')
        z.write(a.out / 'preview.png','preview.png')
    print(vars(a), 'selected kernel:', detail, 'size:', rgb.size)


if __name__ == '__main__':
    main()
