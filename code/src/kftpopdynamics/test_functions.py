import numpy as np
import matplotlib.pyplot as plt
from kftpopdynamics.lattice_class import Lattice_site


def track_max(lattice : Lattice_site | np.ndarray, dt : float = 0) -> np.ndarray:
    """
    Takes Lattice_site class and computes ndarray of percentage time that the max was in a given lattice site.
    """

    if type(lattice) == Lattice_site:
        L = lattice.lat_size
        dt = lattice.dt

        time_series = lattice.time_series


    else:
        time_series = lattice
        L = int(np.sqrt(len(time_series[0])))
        dt = dt


    time = np.arange(0, len(time_series) * dt, dt)

    time_series = np.array([max(enumerate(abs(values)), key=lambda item: item[1]) for values in time_series])

    indices = time_series[:, 0]


    time_average_max = np.zeros(shape=(L**2))


    for idx in indices:
        time_average_max[int(idx)] += 1


    time_average_max /= sum(time_average_max)

    return time_average_max.reshape(L, L)
