"""Reading the game's map from screen frames: where the map window is, how far it's
zoomed and panned, and where the player's pin is.

All of it works on plain numpy RGB arrays, so it can be tested on saved screenshots.
"""

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

MAP_W, MAP_H = 2000, 1850

# The game's map picture sits a little low and wide inside its frame. Measured on the
# hand-drawn marks both pictures share, at the game's default zoom.
FRAME_FIT = (-0.0074, 0.0182, 1.009, 1.0105)   # x shift, y shift, width, height (fractions of the frame)


# ---------- map frame ----------

def _grey(c):
    lo, hi = c.min(axis=-1), c.max(axis=-1)
    return (lo > 200) & (hi < 240) & (hi - lo < 14)


def detect_map_frame(rgb):
    """Find the light grey frame around the in-game map. Returns its inside as (x, y, w, h)."""
    step = 2  # work on every second pixel; the frame is several pixels thick
    small = rgb[::step, ::step].astype(np.int16)
    H, W = small.shape[:2]
    grey = _grey(small)
    rows = np.nonzero(grey.sum(axis=1) > W * 0.15)[0]
    cols = np.nonzero(grey.sum(axis=0) > H * 0.25)[0]
    if len(rows) < 2 or len(cols) < 2:
        return None

    def runs(idx):
        out, start = [], idx[0]
        for a, b in zip(idx, idx[1:]):
            if b != a + 1:
                out.append((start, a))
                start = b
        out.append((start, idx[-1]))
        return out

    rg, cg = runs(rows), runs(cols)
    if len(rg) < 2 or len(cg) < 2:
        return None
    top, bottom = (rg[0][1] + 1) * step, rg[-1][0] * step
    left, right = (cg[0][1] + 1) * step, cg[-1][0] * step
    if right - left < W * step * 0.2 or bottom - top < H * step * 0.3:
        return None

    # pin each edge down to the exact pixel along the middle row and column
    def inner_edge(line, approx, inward):
        g = _grey(line.astype(np.int16))
        for i in range(approx - 4 * inward, approx + 5 * inward, inward):
            if 0 < i < len(g) and g[i - inward] and not g[i]:
                return i
        return approx

    mid_y, mid_x = (top + bottom) // 2, (left + right) // 2
    left = inner_edge(rgb[mid_y], left, 1)
    right = inner_edge(rgb[mid_y], right - 1, -1) + 1
    top = inner_edge(rgb[:, mid_x], top, 1)
    bottom = inner_edge(rgb[:, mid_x], bottom - 1, -1) + 1
    return int(left), int(top), int(right - left), int(bottom - top)


def frame_still_open(rgb, frame):
    """Cheap check that the map frame is still where it was: its top and left edges are grey."""
    x, y, w, h = frame
    H, W = rgb.shape[:2]
    if x < 3 or y < 3 or x + w + 3 > W or y + h + 3 > H:
        return False
    top = rgb[y - 3, x: x + w: 4].astype(np.int16)
    left = rgb[y: y + h: 4, x - 3].astype(np.int16)
    return _grey(top).mean() > 0.7 and _grey(left).mean() > 0.7


def default_view(frame):
    """Where our map sits on screen at the game's default zoom: (ox, oy, mx, my).
    ox, oy are relative to the frame's top-left; mx, my are screen pixels per map pixel."""
    x, y, w, h = frame
    fx, fy, fw, fh = FRAME_FIT
    return fx * w, fy * h, w * fw / MAP_W, h * fh / MAP_H


# ---------- matching (normalised cross-correlation with FFTs) ----------

def _fast_len(n):
    """Smallest size >= n made only of 2s, 3s and 5s, which FFTs handle quickly."""
    best = 1 << max(0, (n - 1).bit_length())
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            p = p35
            while p < n:
                p *= 2
            best = min(best, p)
            p35 *= 3
        p5 *= 5
    return best


class Reference:
    """A picture to search in, with its FFT and running sums kept for reuse."""

    def __init__(self, img):
        self.img = img
        H, W = img.shape
        self.shape = (_fast_len(H), _fast_len(W))
        self.fft = np.fft.rfft2(img, self.shape)
        self.s1 = np.pad(img, ((1, 0), (1, 0))).cumsum(0, dtype=np.float32).cumsum(1, dtype=np.float32)
        self.s2 = np.pad(img * img, ((1, 0), (1, 0))).cumsum(0, dtype=np.float32).cumsum(1, dtype=np.float32)


def _window(s, h, w):
    return s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]


class Template:
    """A picture to look for, with its FFT kept per size, since the fine search looks for the
    same shrunk frame many times."""

    def __init__(self, img):
        self.t = img - img.mean()
        self.norm = float(np.sqrt((self.t * self.t).sum()))
        self.ffts = {}

    def fft(self, shape):
        if shape not in self.ffts:
            self.ffts[shape] = np.conj(np.fft.rfft2(self.t, shape))
        return self.ffts[shape]


def ncc(ref, tpl):
    """Slide tpl over ref (arrays, or a Reference and a Template). Returns (score, y, x) of the
    best match, with sub-pixel x, y. The FFTs only need to be as big as ref: for the shifts
    we look at, tpl never wraps around."""
    if not isinstance(ref, Reference):
        ref = Reference(ref)
    if not isinstance(tpl, Template):
        tpl = Template(tpl)
    H, W = ref.img.shape
    h, w = tpl.t.shape
    if h > H or w > W or h < 8 or w < 8 or tpl.norm < 1e-3:
        return -1.0, 0.0, 0.0
    tn = tpl.norm
    corr = np.fft.irfft2(ref.fft * tpl.fft(ref.shape), ref.shape)[: H - h + 1, : W - w + 1]
    s1, s2 = _window(ref.s1, h, w), _window(ref.s2, h, w)
    var = np.maximum(s2 - s1 * s1 / (h * w), 1e-3)
    score = corr / (np.sqrt(var) * tn)
    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    best = float(score[iy, ix])

    def sub(c, m, p):  # parabola through three neighbours
        d = c - 2 * m + p
        return 0.0 if abs(d) < 1e-9 else 0.5 * (c - p) / d

    dy = sub(score[iy - 1, ix], best, score[iy + 1, ix]) if 0 < iy < score.shape[0] - 1 else 0.0
    dx = sub(score[iy, ix - 1], best, score[iy, ix + 1]) if 0 < ix < score.shape[1] - 1 else 0.0
    return best, iy + dy, ix + dx


def to_grey(rgb):
    """The picture as 'how green is it': land stands out from sea, while white place names
    (drawn in different spots in the game than on our map) mostly fade into the sea."""
    rgb = rgb.astype(np.float32)
    return np.clip(rgb[..., 1] - rgb[..., 2], -20, 80)


# FFTs and resizing let go of Python's lock, so the zoom search can use several cores
POOL = ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 2))
PAIR_POOL = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 2))   # for the two sides of each zoom step

# Shrinking by a lot is much faster when Pillow first box-shrinks by a whole factor
REDUCE = 1.5


def _resize(grey, size, box=None):
    img = Image.fromarray(grey.astype(np.float32), mode="F")
    size = (max(1, int(size[0])), max(1, int(size[1])))
    return np.asarray(img.resize(size, Image.BILINEAR, box=box, reducing_gap=REDUCE), dtype=np.float32)


class MapMatcher:
    """Works out the in-game map's zoom and pan by matching the frame's contents against our map.

    Each frame it first refines the last known view, which is quick. If that match is
    clearly worse than the matches it has been getting (as after a big zoom step), it also
    searches every zoom level from scratch and keeps whichever is better.
    """

    LEVELS = (8, 4, 2)    # map pixels per reference pixel, for the full search
    MIN_TPL = 64          # use the coarsest level that still leaves the frame this wide
    FINE_WIDTH = 300      # the frame is shrunk to about this width for fine matching
    MARGIN = 20           # how far (in shrunk-frame pixels) the fine match looks around

    def __init__(self, map_path, aspect=None):
        ref = to_grey(np.asarray(Image.open(map_path).convert("RGB"), dtype=np.float32))
        # padded copy so a view that runs past the map's edge can still be cut out
        self.pad = 900
        self.ref_img = Image.fromarray(np.pad(ref, self.pad, mode="edge"), mode="F")
        self.levels = {L: Reference(_resize(ref, (MAP_W / L, MAP_H / L))) for L in self.LEVELS}
        self.aspect = aspect      # my / mx; None means "take it from the frame"
        self.view = None          # last good (ox, oy, mx, my)
        self.score = 0.0
        self.typical = None       # running average of good match scores

    def reset(self):
        self.view = None

    def match(self, rgb, frame):
        """Returns (ox, oy, mx, my, score) or None. ox, oy are relative to the frame."""
        x, y, w, h = frame
        crop = to_grey(rgb[y: y + h, x: x + w])
        k = self.FINE_WIDTH / w
        small = Template(_resize(crop, (w * k, h * k)))
        base = default_view(frame)
        aspect = self.aspect or base[3] / base[2]

        result = self._fine(small, k, crop.shape, self.view, aspect, climbs=3) if self.view else None
        if self._doubtful(result):
            # first look near the last zoom (a scroll step or two away), then everywhere
            ranges = [(self.view[2] / 2.2, self.view[2] * 2.2)] if self.view else []
            ranges.append((base[2] * 0.92, base[2] * 9))
            for lo, hi in ranges:
                guesses = self._coarse(crop, lo, hi, aspect)
                for cand in POOL.map(lambda g: self._fine(small, k, crop.shape, g, aspect, 0.02), guesses):
                    if cand and (result is None or cand[4] > result[4]):
                        result = cand
                if not self._doubtful(result):
                    break
            if result:   # polish the winner with smaller zoom steps
                result = self._fine(small, k, crop.shape, result[:4], aspect, 0.006) or result
        if result and result[4] >= 0.4:
            self.view, self.score = result[:4], result[4]
            self.typical = result[4] if self.typical is None else 0.8 * self.typical + 0.2 * result[4]
            return result
        self.view = None
        return None

    def _doubtful(self, result):
        return result is None or result[4] < 0.55 or bool(self.typical and result[4] < self.typical - 0.12)

    def _coarse(self, crop, lo, hi, aspect, keep=2):
        """Try zoom levels from lo to hi (screen pixels per map pixel). Returns the best few
        views, each at a clearly different zoom."""
        h, w = crop.shape
        zooms = []
        m = lo
        while m < hi:
            zooms.append(m)
            m *= 1.08

        def try_zoom(m):
            mx, my = m, m * aspect
            L = next((L for L in self.LEVELS if w / (mx * L) >= self.MIN_TPL), self.LEVELS[-1])
            ref = self.levels[L]
            tw, th = w / (mx * L), h / (my * L)
            # when zoomed out the frame can show more than the map: match its middle only
            cw, ch = min(tw, ref.img.shape[1] - 2), min(th, ref.img.shape[0] - 2)
            if cw <= 10 or ch <= 10:
                return None
            tpl = _resize(crop, (cw, ch), box=((tw - cw) / 2 * w / tw, (th - ch) / 2 * h / th,
                                               (tw + cw) / 2 * w / tw, (th + ch) / 2 * h / th))
            s, py, px = ncc(ref, tpl)
            # map coordinate of the frame's top-left corner
            x0, y0 = (px - (tw - cw) / 2) * L, (py - (th - ch) / 2) * L
            return s, -x0 * mx, -y0 * my, mx, my

        found = sorted((f for f in POOL.map(try_zoom, zooms) if f), key=lambda f: -f[0])
        best = []
        for f in found:
            if f[0] < 0.25:
                break
            if all(abs(np.log(f[3] / b[3])) > 0.08 for b in best):
                best.append(f)
            if len(best) == keep:
                break
        return [b[1:] for b in best]

    def _fine(self, small, k, crop_shape, view, aspect, step=0.012, climbs=10):
        """Refine a known view: climb to the zoom whose match scores best, fit a curve through
        the last three scores to land between steps, and find the shift at that zoom."""
        centre = self._shift(small, k, crop_shape, view, aspect, 1.0)
        if centre is None:
            return None
        if self.typical and climbs < 10 and centre[4] < self.typical - 0.25:
            return centre    # clearly lost (a big zoom step): leave it to the full search
        for _ in range(climbs):
            lo, hi = PAIR_POOL.map(lambda f: self._shift(small, k, crop_shape, centre[:4], aspect, f),
                                   (1 - step, 1 + step))
            a = lo[4] if lo else -1.0
            c = hi[4] if hi else -1.0
            b = centre[4]
            if a > b or c > b:
                centre = lo if a > c else hi
                continue
            d = a - 2 * b + c
            if d < -1e-9:
                off = max(-1.0, min(1.0, 0.5 * (a - c) / d))
                refined = self._shift(small, k, crop_shape, centre[:4], aspect, 1 + off * step)
                if refined and refined[4] >= b - 0.005:
                    centre = refined
            break
        return centre

    def _shift(self, small, k, crop_shape, view, aspect, f):
        """Match the shrunk frame against our map at zoom view.mx * f. Returns a view and score."""
        h, w = crop_shape
        sh, sw = small.t.shape
        margin = self.MARGIN
        ox, oy, mx, my = view
        mxs = mx * f
        mys = mxs * aspect
        # keep the frame centre fixed while changing zoom
        cx, cy = w / 2, h / 2
        ox2, oy2 = cx - (cx - ox) * (mxs / mx), cy - (cy - oy) * (mys / my)
        # the map region the shrunk frame shows, plus a margin to search in
        px_map_x, px_map_y = 1 / (k * mxs), 1 / (k * mys)     # map px per shrunk-frame px
        x0 = -ox2 / mxs - margin * px_map_x
        y0 = -oy2 / mys - margin * px_map_y
        x1 = x0 + (sw + 2 * margin) * px_map_x
        y1 = y0 + (sh + 2 * margin) * px_map_y
        p = self.pad
        if x0 + p < 0 or y0 + p < 0 or x1 + p > self.ref_img.width or y1 + p > self.ref_img.height:
            return None
        patch = np.asarray(self.ref_img.resize((sw + 2 * margin, sh + 2 * margin), Image.BILINEAR,
                                               box=(x0 + p, y0 + p, x1 + p, y1 + p), reducing_gap=REDUCE),
                           dtype=np.float32)
        s, py, px = ncc(patch, small)
        nx0 = x0 + px * px_map_x       # map coordinate of the frame's top-left
        ny0 = y0 + py * px_map_y
        return -nx0 * mxs, -ny0 * mys, mxs, mys, s


# ---------- player pin ----------

def find_pin(rgb):
    """Find the game's orange player pin. Returns its tip as (x, y) in pixels, or None.

    The pin is an orange teardrop with a dark hole in its upper half and a white outline.
    """
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    mask = (r > 210) & (g > 115) & (g < 205) & (b < 95) & (r - b > 150)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or len(xs) > 60_000:
        return None
    H, W = mask.shape
    seen = np.zeros_like(mask)
    best = None
    for y0, x0 in zip(ys, xs):
        if seen[y0, x0]:
            continue
        seen[y0, x0] = True
        stack, pts = [(y0, x0)], []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if len(pts) < 25:
            continue
        py = np.array([p[0] for p in pts])
        px = np.array([p[1] for p in pts])
        x0b, x1b, y0b, y1b = px.min(), px.max(), py.min(), py.max()
        w, h = x1b - x0b + 1, y1b - y0b + 1
        if not 8 <= w <= 90 or not 1.2 <= h / w <= 2.6:
            continue
        # a teardrop: wide at the top, narrow at the bottom
        top_w = np.ptp(px[py < y0b + h * 0.4]) + 1
        bot_w = np.ptp(px[py > y0b + h * 0.75]) + 1 if (py > y0b + h * 0.75).any() else 0
        if bot_w > top_w * 0.75:
            continue
        cx = (x0b + x1b) / 2
        hole = rgb[int(y0b + h * 0.3), int(cx)]
        if hole.max() > 120:
            continue
        # white outline just outside the orange on both sides
        ly, lx, rx = int(y0b + h * 0.3), int(x0b) - 3, int(x1b) + 3
        white = 0
        for xx in range(max(0, lx - 2), min(W, lx + 2)):
            white += rgb[ly, xx].min() > 185
        for xx in range(max(0, rx - 2), min(W, rx + 2)):
            white += rgb[ly, xx].min() > 185
        score = len(pts) * (1.5 if white else 1.0) * (1 - bot_w / max(top_w, 1))
        if best is None or score > best[0]:
            best = (score, cx, y1b + w * 0.45)
    return (best[1], best[2]) if best else None


class PinFilter:
    """Smooths pin positions and ignores one-off jumps."""

    def __init__(self):
        self.history = deque(maxlen=5)
        self.pending = None

    def add(self, pos):
        if pos is None:
            return self.current()
        if self.history:
            last = self.history[-1]
            jump = np.hypot(pos[0] - last[0], pos[1] - last[1])
            if jump > 120:
                # a big jump has to show up twice in a row before we believe it
                if self.pending and np.hypot(pos[0] - self.pending[0], pos[1] - self.pending[1]) < 40:
                    self.history.clear()
                    self.pending = None
                else:
                    self.pending = pos
                    return self.current()
        self.pending = None
        self.history.append(pos)
        return self.current()

    def current(self):
        if not self.history:
            return None
        xs = sorted(p[0] for p in self.history)
        ys = sorted(p[1] for p in self.history)
        return xs[len(xs) // 2], ys[len(ys) // 2]
