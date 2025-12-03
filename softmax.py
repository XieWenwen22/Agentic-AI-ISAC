import math

import numpy as np


def softmax(arr):
    exp_arr_total = np.sum(np.exp(arr))
    softmax_arr = np.zeros(len(arr))
    for i in range(len(arr)):
        softmax_arr[i] = math.exp(arr[i])/exp_arr_total
    return softmax_arr
