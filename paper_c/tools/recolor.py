"""Paper C recolouring and pigment-score utilities (pre-registration v1, 2026-12-05 15:49 PST).

All colour operations happen in linear RGB. Pipeline for every condition (including the control P0):
decode sRGB uint8 -> linear -> multiply by per-channel transmittance T -> add signal-dependent noise
-> back to sRGB -> round to uint8 -> JPEG quality 95, 4:4:4 (no chroma subsampling).
"""
import io
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, generate_binary_structure
from skimage.color import rgb2lab, rgb2gray

WL = np.array([611.0, 549.0, 464.0])            # effective R, G, B wavelengths (dominant wavelengths of sRGB primaries)
MEL_REL = (WL / 500.0) ** -3.48                 # melanin optical-density shape (Jacques 2013), R,G,B
# CVRL lenssmj.csv (Stockman, MacLeod & Johnson 1993 / Wyszecki & Stiles 1982), interpolated at WL
_LW = np.array([460, 465, 545, 550, 610, 615.0]); _LD = np.array([0.225, 0.215, 0.087, 0.081, 0.021, 0.017])
LENS_REL = np.interp(WL, _LW, _LD)
Y_W = np.array([0.2126, 0.7152, 0.0722])        # linear-RGB luminance weights (Rec. 709 / sRGB)
JPEG_KW = dict(format="JPEG", quality=95, subsampling=0)


def srgb_to_linear(u8):
    x = np.asarray(u8, dtype=np.float64) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb_u8(lin):
    x = np.clip(lin, 0.0, 1.0)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.clip(np.round(s * 255.0), 0, 255).astype(np.uint8)


def t_melanin(d0):
    """Double-pass transmittance for added melanin optical density d0 at 500 nm."""
    return 10.0 ** (-2.0 * d0 * MEL_REL)


def t_lens(s):
    """Double-pass transmittance for added lens density = s x template."""
    return 10.0 ** (-2.0 * s * LENS_REL)


def luminance(lin):
    return lin @ Y_W


def estimate_noise(lin, fov, patch=8, q=0.10):
    """Poisson-Gaussian var = a*L + b per channel from the flattest patches (lowest gradient decile) inside the FOV.
    Returns arrays a, b of shape (3,), clipped at 0."""
    H, W, _ = lin.shape
    h, w = H // patch * patch, W // patch * patch
    L = lin[:h, :w].reshape(h // patch, patch, w // patch, patch, 3).transpose(0, 2, 1, 3, 4).reshape(-1, patch * patch, 3)
    F = fov[:h, :w].reshape(h // patch, patch, w // patch, patch).transpose(0, 2, 1, 3).reshape(-1, patch * patch).all(1)
    L = L[F]
    g = np.abs(np.diff(L.reshape(-1, patch, patch, 3).mean(3), axis=1)).mean((1, 2))  # vertical gradient proxy
    keep = g <= np.quantile(g, q)
    a, b = np.zeros(3), np.zeros(3)
    for c in range(3):
        m, v = L[keep, :, c].mean(1), L[keep, :, c].var(1)
        A = np.vstack([m, np.ones_like(m)]).T
        coef, *_ = np.linalg.lstsq(A, v, rcond=None)
        a[c], b[c] = max(coef[0], 0.0), max(coef[1], 0.0)
    return a, b


def noise_field(lin, t, a, b, seed):
    """Extra Gaussian noise so a channel darkened by t has the noise of a darker capture:
    var_extra = a*L*t*(1-t) + b*(1-t^2) (only for t<1). Same seed -> same standard-normal field."""
    t = np.asarray(t, dtype=np.float64)
    tt = np.minimum(t, 1.0)
    var = a * lin * tt * (1 - tt) + b * (1 - tt ** 2)
    z = np.random.default_rng(seed).standard_normal(lin.shape)
    return z * np.sqrt(np.maximum(var, 0.0))


def render(lin, t, extra_noise=None):
    out = lin * np.asarray(t)[None, None, :]
    if extra_noise is not None:
        out = out + extra_noise
    return linear_to_srgb_u8(out)


def jpeg_bytes(u8):
    buf = io.BytesIO(); Image.fromarray(u8).save(buf, **JPEG_KW); return buf.getvalue()


def background_mask(rgb_u8, vessel, disc):
    """RPS background mask (Rajesh et al. 2025, extract_pigmentation.get_inverted_masks), with our AutoMorph masks."""
    mask = (vessel > 0) | (disc > 0)
    gray = rgb2gray(rgb_u8)
    mask = mask | (gray <= np.percentile(gray, 0.5))
    it = max(1, 4 * int(rgb_u8.shape[0] / 600))
    mask = binary_dilation(mask, structure=generate_binary_structure(2, 2), iterations=it)
    return ~mask


def median_lab(rgb_u8, bg):
    return np.median(rgb2lab(rgb_u8[bg]), axis=0)  # (L, a, b)


class RPS:
    """Frozen RPS: PCA(2) fitted on (a, b) once; RPS = first component (sign as in the RPS code)."""
    def fit(self, ab):
        from sklearn.decomposition import PCA
        p = PCA(n_components=2).fit(np.asarray(ab))
        if p.components_[0][0] > 0 and p.components_[0][1] > 0:
            p.components_[0] = -p.components_[0]
        self.pca = p; return self

    def __call__(self, ab):
        return self.pca.transform(np.atleast_2d(ab))[:, 0]


# ---- Amendment 1 (2026-12-05): magnitudes are set on the chromatic part of each direction ----
def chroma_unit(rel):
    """Unit vector of a log-transmittance direction with its equal-gain part removed (orthogonal to (1,1,1))."""
    v = np.asarray(rel, float) - np.mean(rel)
    return v / np.linalg.norm(v)


def d0_for_shift(k_sd, sd_proj):
    """Melanin d0 whose chromatic projection equals k_sd x sd_proj (sd of real images' log-colour projection)."""
    u = chroma_unit(MEL_REL)
    return k_sd * sd_proj / (2 * np.log(10) * abs(MEL_REL @ u))


def s_for_shift(shift_proj):
    u = chroma_unit(LENS_REL)
    return shift_proj / (2 * np.log(10) * abs(LENS_REL @ u))


def log_bg_colour(lin, bg):
    """log of mean linear background RGB (the space in which directions and magnitudes are defined)."""
    return np.log(lin[bg].mean(0))


def proj_melanin(x_log):
    """Chromatic projection along MORE melanin (positive = more pigmented)."""
    return -(np.asarray(x_log) @ chroma_unit(MEL_REL))


def proj_lens(x_log):
    return -(np.asarray(x_log) @ chroma_unit(LENS_REL))


# ---- Amendment 2 (2026-12-05): noise estimator used in the runs (replaces estimate_noise) ----
def estimate_noise_pooled(pairs, patch=8, q=0.10):
    """Poisson-Gaussian var = a*L + b per channel, pooled over images.
    Noise variance per 8x8 patch = variance of (pixel - 3x3 local mean) x 9/8; patches = flattest decile by the
    variance of a 5x5-smoothed copy (structure), inside the FOV. Mock test: recovers a within 3% without JPEG;
    JPEG q95 lowers the estimate (so the added noise is a lower bound). Negative a or b are set to 0."""
    from scipy.ndimage import uniform_filter
    MS, VS = [[], [], []], [[], [], []]
    P = patch
    for lin, fov in pairs:  # iterable of (linear image, FOV mask); a generator keeps memory low
        res = (lin - uniform_filter(lin, size=(3, 3, 1))) * np.sqrt(9 / 8)
        sm = uniform_filter(lin, size=(5, 5, 1))
        H, W, _ = lin.shape; h, w = H // P * P, W // P * P
        f = lambda A: A[:h, :w].reshape(h // P, P, w // P, P, -1).transpose(0, 2, 1, 3, 4).reshape(-1, P * P, A.shape[-1])
        Lp, Rp, Sp = f(lin), f(res), f(sm); Fp = f(fov[..., None].astype(float))[..., 0].all(1)
        flat = Sp.var(1).mean(1); keep = Fp & (flat <= np.quantile(flat[Fp], q))
        for c in range(3): MS[c].append(Lp[keep, :, c].mean(1)); VS[c].append(Rp[keep, :, c].var(1))
    a, b = np.zeros(3), np.zeros(3)
    for c in range(3):
        m, v = np.concatenate(MS[c]), np.concatenate(VS[c])
        co, *_ = np.linalg.lstsq(np.vstack([m, np.ones_like(m)]).T, v, rcond=None)
        a[c], b[c] = max(co[0], 0.0), max(co[1], 0.0)
    return a, b
