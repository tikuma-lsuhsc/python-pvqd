import wave

import numpy as np


def wavread(
    file: str,
    tstart: float | None = None,
    tend: float | None = None,
    normalize: bool = True,
) -> tuple[int, np.ndarray]:
    """read .WAV file

    :param file: WAV filepath
    :param tstart: time of the first sample in seconds, defaults to start with
        the first sample
    :param tend: time of the last sample in seconds, defaults to end with the
        last sample
    :param normalize: True to return sample values between -1.0 and 1.0;
        False to return the stored values, defaults to True
    :return fs: sampling rate in samples/second
    :return x:
    """

    with wave.open(file) as wobj:
        nchannels, sampwidth, framerate, nframes, *_ = wobj.getparams()
        dtype = f"<i{sampwidth}" if sampwidth > 1 else "u1"
        n0 = round(framerate * tstart) if tstart else 0
        n1 = round(framerate * tend) if tend else nframes
        b = wobj.readframes(n1 - n0)

    x = np.frombuffer(b, dtype, offset=n0 * nchannels * sampwidth)

    if nchannels > 1:
        x = x.reshape(-1, nchannels)

    if normalize:
        x = x / 2.0 ** (sampwidth * 8 - 1 if sampwidth > 1 else 8)

    return framerate, x
