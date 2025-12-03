import warnings
import sys, os

curr_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(curr_dir) # move to src
sys.path.append(parent_dir)

from benchmarking import run_benchmarks

warnings.filterwarnings("ignore")

pluginlist = ["ctgan", "tvae", "nflow", "survival_gan"]
repeats = 10
all_datasets = ["gbsg2", "aids", "metabric"]
# privacy_plugin = ["dpgan"]

run_benchmarks(pluginlist, all_datasets, repeats, "")

