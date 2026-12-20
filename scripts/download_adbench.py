"""Download the ADBench datasets added in the revision (comment 7) to data/adbench/.

The files are read from a pinned commit of the ADBench repository
(https://github.com/Minqi824/ADBench) and checked against their SHA256.
They are not redistributed with this repository.

    python scripts/download_adbench.py              # InternetAds, Speech, Backdoor, Census
    python scripts/download_adbench.py Speech       # a subset
"""

import hashlib
import os
import sys
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from dpnsa.datasets_extra import ADBENCH_DIR, ADBENCH_FILES  # noqa: E402

COMMIT = "3dac8221081e190f157d78e93bfa8867f90d0965"
URL = "https://raw.githubusercontent.com/Minqi824/ADBench/{c}/adbench/datasets/Classical/{f}"
SHA256 = {
    "17_InternetAds.npz": "bdd8ad5cf5bf2cb96cba53dde30d522d0f6a279083a8e2bc7efbac5981b04385",
    "36_speech.npz": "aa647e9e3af9b021fc991bdf091e02ec8724fa8e9d3e8edf5394a8e6fe840190",
    "3_backdoor.npz": "164481cd9688306b0742c25e996c876ba561ee975629b9fdb53f8ee51b1ed911",
    "9_census.npz": "6739999359a3b8c285ea902943732c3d6a331d776e6333a7d991198bd2686b56",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(names):
    os.makedirs(ADBENCH_DIR, exist_ok=True)
    ok = True
    for name in names:
        f = ADBENCH_FILES[name]
        dst = os.path.join(ADBENCH_DIR, f)
        if not os.path.exists(dst):
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(URL.format(c=COMMIT, f=f), dst)
        good = sha256(dst) == SHA256[f]
        ok &= good
        print(f"  {name:12s} {f:22s} {'OK' if good else 'CHECKSUM MISMATCH'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1:] or list(ADBENCH_FILES))
