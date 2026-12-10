"""Bin extracted CARLA-DVS sequence folders into one npz.
usage: python prep_carla.py <folder containing sequence dirs> <out.npz>
Needs only numpy. Run where the 15 GB archive was extracted."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from looming_snn.data import prep_folder
prep_folder(sys.argv[1], sys.argv[2])
