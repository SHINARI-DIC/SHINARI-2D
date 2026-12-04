import numpy as np


def make_blobs(rng, w, h, density_px2=30.0, sigma=1.8, margin=14):
    n = int((w + 2 * margin) * (h + 2 * margin) / density_px2)
    xs = rng.uniform(-margin, w + margin, n)
    ys = rng.uniform(-margin, h + margin, n)
    amp = rng.uniform(0.3, 1.0, n)
    return xs, ys, amp, float(sigma)


def render_translation(blobs, w, h, dx, dy):
    """模様を (dx, dy) だけ平行移動した画像（float64）。g(X) = f(X - d)。"""
    xs, ys, amp, sigma = blobs
    img = np.zeros((h, w), np.float64)
    r = int(np.ceil(4.5 * sigma)) + 1
    inv = 1.0 / (2.0 * sigma * sigma)
    ax = np.arange(w, dtype=np.float64)
    ay = np.arange(h, dtype=np.float64)
    for xk, yk, a in zip(xs + dx, ys + dy, amp):
        x0 = int(round(xk)); y0 = int(round(yk))
        xa, xb = max(0, x0 - r), min(w, x0 + r + 1)
        ya, yb = max(0, y0 - r), min(h, y0 + r + 1)
        if xa >= xb or ya >= yb:
            continue
        gx = np.exp(-((ax[xa:xb] - xk) ** 2) * inv)
        gy = np.exp(-((ay[ya:yb] - yk) ** 2) * inv)
        img[ya:yb, xa:xb] += a * np.outer(gy, gx)
    return img


def unit_pattern_pair(seed, w, h, shifts):
    """(参照, [対象…])。float64。参照の平均 0、標準偏差 1。対象は参照の正確な平行移動。"""
    rng = np.random.default_rng(seed)
    blobs = make_blobs(rng, w, h)
    ref = render_translation(blobs, w, h, 0.0, 0.0)
    mean = float(ref.mean()); std = float(ref.std())
    curs = [render_translation(blobs, w, h, dx, dy) for dx, dy in shifts]
    return (ref - mean) / std, [(c - mean) / std for c in curs]


def dense_pattern_pair(seed, w, h, shifts, margin=14):
    """(参照, [対象…])。float64。斑点が 8 px² に 1 個、広がり 1.3 px の密な模様。
    参照の平均 0、標準偏差 1。対象は参照の正確な平行移動。"""
    rng = np.random.default_rng(seed)
    blobs = make_blobs(rng, w, h, density_px2=8.0, sigma=1.3, margin=margin)
    ref = render_translation(blobs, w, h, 0.0, 0.0)
    mean = float(ref.mean()); std = float(ref.std())
    curs = [render_translation(blobs, w, h, dx, dy) for dx, dy in shifts]
    return (ref - mean) / std, [(c - mean) / std for c in curs]


def to_uint8(unit, mean, std):
    """平均 mean、標準偏差 std の uint8 の画像（四捨五入して 0〜255 に切る）。"""
    return np.clip(np.rint(mean + std * unit), 0, 255).astype(np.uint8)

def zncc_surface64(patch, tmpl):
    """float64 で計算したゼロ平均正規化相互相関の面（cv2.TM_CCOEFF_NORMED の代わり）。"""
    t = np.asarray(tmpl, dtype=np.float64)
    p = np.asarray(patch, dtype=np.float64)
    centre = float(t.mean())
    t0 = t - centre
    tn = float(np.sqrt((t0 * t0).sum()))
    win = np.lib.stride_tricks.sliding_window_view(p - centre, t.shape)
    wm = win.mean(axis=(2, 3), keepdims=True)
    w0 = win - wm
    num = (w0 * t0).sum(axis=(2, 3))
    den = tn * np.sqrt((w0 * w0).sum(axis=(2, 3)))
    out = np.zeros(num.shape, dtype=np.float64)
    ok = den > 0.0
    out[ok] = num[ok] / den[ok]
    return out


def float64_truth_cv2():
    import cv2

    class Float64TruthCV2:
        def __getattr__(self, name):
            return getattr(cv2, name)

        def matchTemplate(self, image, templ, method):
            if method != cv2.TM_CCOEFF_NORMED:
                raise ValueError("float64 truth only supports TM_CCOEFF_NORMED")
            return zncc_surface64(image, templ)

    return Float64TruthCV2()


def run_engine(ref, frames, roi, *, native=False, truth=False, monkeypatch=None, **params):
    from src.core import dic_engine

    options = dict(subset_size=21, step_size=10, search_range=10,
                   method="TplMatch", subpixel_method="parabola", n_workers=1)
    options.update(params)
    options["extra"] = dict(options.get("extra", {}))
    options["extra"].pop("intensity_mode", None)
    if native and not truth:
        options["extra"]["intensity_mode"] = "native"

    def analyze(reference, targets):
        engine = dic_engine.DICEngine(dic_engine.DICParameters(**options))
        try:
            engine.set_reference_image(reference, roi)
            output = []
            for frame in targets:
                result = engine.process_frame(frame)
                output.append((result.displacements[..., 0].astype(np.float64),
                               result.displacements[..., 1].astype(np.float64),
                               result.correlation.astype(np.float64)))
            return output
        finally:
            engine.close()

    if truth:
        from src.core import correlation_rematch

        with monkeypatch.context() as patcher:
            # Cover the candidate matching calls made after IC-GN as well as
            # the initial match; real OpenCV does not accept float64 inputs.
            oracle = float64_truth_cv2()
            patcher.setattr(dic_engine, "cv2", oracle)
            patcher.setattr(correlation_rematch, "cv2", oracle)
            return analyze(np.asarray(ref, dtype=np.float64),
                           (np.asarray(frame, dtype=np.float64) for frame in frames))
    return analyze(ref, frames)


def max_abs_diff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    finite = np.isfinite(a) & np.isfinite(b)
    assert finite.any(), "difference comparison must contain finite values"
    return float(np.max(np.abs(a[finite] - b[finite])))


def nan_mismatch(a, b):
    return int(np.count_nonzero(np.isfinite(a) != np.isfinite(b)))


def write_tiff_folder(folder, frames):
    from pathlib import Path
    import tifffile

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        tifffile.imwrite(folder / f"frame{index:03d}.tif", frame)


def write_multipage_tiff(path, frames):
    import tifffile

    stack = np.stack(frames)
    # A three-frame grayscale stack must not be inferred as planar RGB.
    kwargs = {"photometric": "minisblack"} if stack.ndim == 3 else {}
    tifffile.imwrite(path, stack, **kwargs)


def write_png_folder(folder, frames):
    from pathlib import Path
    import cv2

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        if not cv2.imwrite(str(folder / f"frame{index:03d}.png"), frame):
            raise OSError("OpenCV could not write the PNG fixture")


def write_mjpg_avi(path, frames):
    import cv2
    import pytest

    frames = list(frames)
    height, width = frames[0].shape
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"),
                             30.0, (width, height), isColor=False)
    try:
        if not writer.isOpened():
            pytest.skip("Motion-JPEG AVI encoder is not available in this OpenCV build")
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


speckle_series = unit_pattern_pair
