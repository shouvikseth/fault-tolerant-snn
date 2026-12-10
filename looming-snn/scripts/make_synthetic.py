"""Generate the SYNTHETIC stand-in dataset and bin it."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from looming_snn.synth import write_dataset
from looming_snn.data import prep_folder
root = sys.argv[1]; out = sys.argv[2]
write_dataset(root, n_per_type=(80, 60, 60, 80))
prep_folder(root, out)
