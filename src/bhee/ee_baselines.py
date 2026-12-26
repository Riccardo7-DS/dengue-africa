"""phase4_scarcity.py (EE2, EE2-P, EE3-P) with the corrected neighbour rates of bhee.data; same options.

Usage  PYTHONPATH=src python -m bhee.ee_baselines --horizons 1 --scenarios short --periods B --models EE2 EE3 \\
           --save_predictions --prior_sd_by_model EE2-P=0.25 EE3-P=0.1 --tag h1 --out_dir outputs/bhee/baselines_v2/ee2p
"""
from bhee.data import correct_neighbours

if __name__ == "__main__":
    import phase4_scarcity
    correct_neighbours()
    phase4_scarcity.main()
