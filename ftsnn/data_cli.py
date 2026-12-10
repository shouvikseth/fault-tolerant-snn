"""python -m ftsnn.data_cli download --dir data/shd   |   synthetic --dir data/synth"""
import argparse

from .data import download_shd, make_synthetic

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["download", "synthetic"])
ap.add_argument("--dir", required=True)
a = ap.parse_args()
download_shd(a.dir) if a.cmd == "download" else make_synthetic(a.dir)
print("done")
