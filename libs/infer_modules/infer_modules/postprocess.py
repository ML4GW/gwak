import numpy as np


def tophat_integrate(
    y: np.ndarray,
    inference_sampling_rate: float,
    integration_window_length: float,
) -> np.ndarray:
    """
    Causal top-hat (boxcar) integration of a 1-D score stream,
    following aframe's Postprocessor.integrate. Each output sample is
    the mean of itself and the preceding window_size - 1 samples.
    The output has the same length as y.
    """
    window_size = int(inference_sampling_rate * integration_window_length) + 1
    if window_size <= 1:
        return y
    window = np.ones((window_size,)) / window_size
    integrated = np.convolve(y, window, mode="full")
    return integrated[: -window_size + 1]


def cluster_events(
    y: np.ndarray,
    inference_sampling_rate: float,
    cluster_window_length: float,
    lower_is_louder: bool = True,
):
    """
    Peak clustering following aframe's Postprocessor.cluster.
    Keeps a sample only if no louder sample lies within the following
    half window, then skips a half window. GWAK scores are more
    anomalous when lower, so by default "louder" means smaller.

    Returns (indices, values): positions in y and the original values.
    """
    if len(y) == 0:
        return np.array([], dtype=int), np.array([], dtype=y.dtype)

    s = -y if lower_is_louder else y
    window_size = int(int(inference_sampling_rate * cluster_window_length) // 2)
    if window_size < 1:
        raise ValueError(
            "cluster_window_length too short for the inference sampling rate"
        )

    indices = []
    i = int(np.argmax(s[:window_size]))
    while i < len(s):
        window = s[i + 1 : i + 1 + window_size]
        if (s[i] < window).any():
            i += int(np.argmax(window)) + 1
        else:
            indices.append(i)
            i += window_size + 1

    indices = np.array(indices, dtype=int)
    return indices, y[indices]
