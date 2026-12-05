"""Where the local copies of the HPC sessions live: <repository>/colab_results_feedback/4_HPC_results, or the directory
named by the environment variable HPC_RESULTS."""
import os
from pathlib import Path

RESULTS = Path(os.environ.get("HPC_RESULTS", Path(__file__).resolve().parents[4] / "colab_results_feedback" / "4_HPC_results"))
