"""Fetch one revision-pinned Hub object and validate its LFS or Git digest."""

import hashlib
import os
from pathlib import Path
import tempfile
import time
import requests


def fetch_file(url, file, destination):
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = file.lfs.sha256 if file.lfs else file.blob_id

    def hasher():
        return (
            hashlib.sha256()
            if file.lfs
            else hashlib.sha1(("blob %d\0" % file.size).encode())
        )

    if dest.exists() and dest.stat().st_size == file.size:
        with dest.open("rb") as f:
            if hashlib.file_digest(f, hasher).hexdigest() == expected:
                return dest
    for attempt in range(4):
        tmp = None
        try:
            digest = hasher()
            with requests.get(
                url,
                params={"download": "true", "t": str(time.time_ns())},
                stream=True,
                timeout=(15, 90),
            ) as response:
                response.raise_for_status()
                with tempfile.NamedTemporaryFile(
                    "wb", dir=dest.parent, delete=False
                ) as f:
                    tmp = Path(f.name)
                    for chunk in response.iter_content(2**20):
                        digest.update(chunk)
                        f.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Hub checksum mismatch for {file.rfilename}")
            os.replace(tmp, dest)
            return dest
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
