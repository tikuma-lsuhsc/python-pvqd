import io
import re
import zipfile
from os import makedirs, path
from shutil import copyfileobj
from typing import IO

import requests
from tqdm import tqdm

home_url = "https://data.mendeley.com/datasets/9dz247gnyb"
download_url = "https://data.mendeley.com/public-api/zip/9dz247gnyb/download"


def get_latest_version(timeout: float | tuple[float, float] = 10.0) -> int:
    """get the latest database version on mendeley.com

    :param timeout: How many seconds to wait for the server to send data before
        giving up, as a float, or a (connect timeout, read timeout) tuple,
        defaults to 10.0 seconds
    :return: dataset version number
    """
    r = requests.get(home_url, timeout=timeout, stream=True)
    return int(r.url.rsplit("/", 1)[-1])


def download_dataset(
    dstdir: str,
    version: int | None = None,
    download_only: bool = False,
    timeout: float | tuple[float, float] = 10.0,
) -> tuple[str | IO[bytes], int]:
    """download and extract the dataset zip file from mendeley.com

    :param dstdir: destination folder
    :param version: specify which version of the database to download,
        defaults to the latest
    :param download_only: True to download the ZIP file and skip unzipping it,
        defaults to False
    :param timeout: How many seconds to wait for the server to send data before
        giving up, as a float, or a (connect timeout, read timeout) tuple,
        defaults to 10.0 seconds
    :return buf_or_zipfile: Either an IO buffer containing the downloaded zipped
        data or the path of the downloaded ZIP file if `download_only=True`.
    :return version: Version of the downloaded dataset

    Note: When unzipped, the base directory of the zipped file structure
        (`"Perceptual Voice Qualities Database (PVQD)"`) will be ignored
    """
    if version is None:
        version = get_latest_version()

    url = f"{download_url}/{version}"

    # Streaming, so we can iterate over the response.
    r = requests.get(url, stream=True, timeout=timeout)
    nbytes = int(r.headers["Content-Length"])
    disposition = r.headers["Content-Disposition"]
    m = re.search(r'filename\="(.+?)"', disposition)
    assert m is not None, "html header not containing expected Content-Disposition"
    filename = m[1]

    dstpath = path.join(dstdir, filename) if path.isdir(dstdir) else dstdir

    # download chunk size in bytes
    block_size = 2048

    with open(dstpath, "bw") if download_only else io.BytesIO() as buf:
        with tqdm(
            desc=f"downloading {filename}",
            total=nbytes,
            unit=" bytes",
            leave=True,
            ncols=80,
        ) as progress_bar:
            for data in r.iter_content(block_size):
                progress_bar.update(len(data))
                buf.write(data)

        if not download_only:
            makedirs(dstdir, exist_ok=True)
            buf.seek(0)  # rewind
            extract_data(dstdir, filename, buf)
            buf.seek(0)  # rewind

        return buf, version


def extract_data(dstdir: str, key: str, buf: str | IO[bytes]):
    """extract downloaded data file

    :param dstdir: data directory to unzip files to
    :param key: file name display for tqdm
    :param buf: zipped byte buffer or path of the downloaded zip file

    Note: When unzipped, the base directory of the zipped file structure
        (`"Perceptual Voice Qualities Database (PVQD)"`) will be ignored
    """

    with (
        zipfile.ZipFile(buf, "r") as f,
        tqdm(
            total=len(members := f.infolist()),
            unit="file",
            desc=f"unzipping {key}",
            ncols=80,
            leave=True,
        ) as pbar,
    ):
        for i in members:
            if getattr(i, "file_size", 0):  # exclude directories
                pathname = i.filename.split("/", 1)[1]
                dirbase = path.dirname(pathname)
                makedirs(path.join(dstdir, dirbase), exist_ok=True)
                with (
                    f.open(i) as fi,
                    open(path.join(dstdir, pathname), "wb") as fo,
                ):
                    copyfileobj(fi, fo)

            pbar.update(1)
