#!/usr/bin/env python3
"""
Reels 7 to 9, made for teachers (and, in reels 8 and 9, their students): fast cuts on the beat from the other reels'
clean footage (montage.py's cutter), with a line at the top and a pill at the bottom for each cut, then the
"Comment GAME and I'll send you the link" end card (cta.py).
  7  Teachers: Monday's starter, sorted      (the save-for-later reel: the four game shows and what you do not need)
  8  Students: send this to your teacher     (the share reel; the second half answers the teacher)
  9  Teachers & students: which game would you pick?  (the comment reel: a number for each game)

  node tools/video/reels/series.js && python3 tools/video/reels/series.py
"""
import json, os, shutil
from PIL import Image
import montage

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = montage.WORK
L = os.path.join(WORK, 'series')
FPS = 60
CUT = montage.beats(4)

C = montage.CUTS   # cascade, jackpot, HOME, star tile, winning path, +£5,000
# (output name, cuts, [(layer, first cut, last cut)])
REELS = {
    7: ('reel-7-teachers', C, [('top7', 0, 1), ('p7_1', 1, 1), ('p7_2', 2, 2), ('p7_3', 3, 3), ('p7_4', 4, 4), ('p7_5', 5, 5)]),
    8: ('reel-8-students', [C[2], C[0], C[1], C[3], C[4], C[5]],
        [('top8a', 0, 2), ('p8a', 1, 2), ('top8b', 3, 5), ('p8b', 4, 5)]),
    9: ('reel-9-pick', [C[0], C[2], C[3], C[4], C[1], C[5]],
        [('top9', 0, 5), ('p9_1', 0, 0), ('p9_2', 1, 1), ('p9_3', 2, 2), ('p9_4', 3, 3), ('p9_5', 4, 5)]),
}

def back_out(t):
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2

def lay(name):
    im = Image.open(os.path.join(L, name + '.png')).convert('RGBA')
    return im.crop(im.getbbox()), im.getbbox()

def put(canvas, layer, scale, alpha):
    im, box = layer
    w, h = max(1, int(im.width * scale)), max(1, int(im.height * scale))
    r = im.resize((w, h), Image.LANCZOS)
    if alpha < 1: r.putalpha(r.getchannel('A').point(lambda v: int(v * alpha)))
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    canvas.alpha_composite(r, (int(cx - w / 2), int(cy - h / 2)))

def build(n):
    name, cuts, texts = REELS[n]
    body = name + '-cuts'
    N = montage.build(body, cuts)
    src, out = os.path.join(WORK, body), os.path.join(WORK, name)
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    A = {t[0]: lay(t[0]) for t in texts}
    for f in range(N):
        bg = Image.open(os.path.join(src, '%05d.jpg' % f)).convert('RGBA')
        for layer, c0, c1 in texts:
            a, b = c0 * CUT, (c1 + 1) * CUT
            if not (a <= f < b) and not (a - 1 <= f < a): continue
            t = min(1.0, (f - a + 1) / 9.0)
            fade = 1.0 if b - f > 7 or c1 == len(cuts) - 1 and b - f > 14 else max(0.0, (b - f) / 7.0)
            if layer.startswith('top') and f < a + 1: t = 1.0 if c0 == 0 else t
            put(bg, A[layer], 0.72 + 0.28 * back_out(t) if t < 1 else 1.0, min(1.0, t * 2.5) * fade)
        bg.convert('RGB').save(os.path.join(out, '%05d.jpg' % f), quality=93)
    shutil.copy(os.path.join(src, 'sounds.json'), os.path.join(out, 'sounds.json'))
    print(name, N, 'frames')

if __name__ == '__main__':
    import sys
    for n in ([int(a) for a in sys.argv[1:]] or REELS): build(n)
