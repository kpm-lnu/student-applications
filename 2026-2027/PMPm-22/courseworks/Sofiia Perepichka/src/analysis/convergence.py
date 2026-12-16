import numpy as np


def compute_order(previous_error, current_error, previous_h, current_h):
    if previous_error is None or current_error is None or min(previous_error,current_error) <= 0:
        return None
    return float(np.log(previous_error/current_error)/np.log(previous_h/current_h))
