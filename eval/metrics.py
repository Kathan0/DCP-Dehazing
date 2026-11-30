"""Standard full-reference metrics (scikit-image), for comparability with published results."""
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(pred, gt):
    return peak_signal_noise_ratio(gt, pred, data_range=1.0)


def ssim(pred, gt):
    return structural_similarity(gt, pred, data_range=1.0, channel_axis=2)


def ciede2000(pred, gt):
    """Mean per-pixel CIEDE2000 colour difference (lower is better)."""
    return float(deltaE_ciede2000(rgb2lab(gt), rgb2lab(pred)).mean())


def all_metrics(pred, gt):
    return {"psnr": psnr(pred, gt), "ssim": ssim(pred, gt), "ciede2000": ciede2000(pred, gt)}
