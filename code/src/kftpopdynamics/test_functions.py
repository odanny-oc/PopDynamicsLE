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

def max_average(lattice : Lattice_site, time: float, index: int = -1) -> np.ndarray :
    """
    Take the lattice_site class and computes ndarray of the average of the field at each lattice point
    """
    L = lattice.lat_size
    dt = lattice.dt
    time_series = abs(np.asarray(lattice.time_series)) #shape = (time/dt, L*L)
    
    lat_points_average = time_series[:index].sum(axis=0)
    
    #print(time_series_3D[].shape)
    
    return lat_points_average.reshape(L, L)

def evolution_lattice_points(lattice : Lattice_site, time: float) -> None :
    """
    Take the lattice_site class and computes ndarray of each lattice point evolution over time
    """
    L = lattice.lat_size
    dt = lattice.dt
    time_series = abs(np.asarray(lattice.time_series)) #shape = (time/dt, L*L)
    time_series = time_series[1:]
    times = np.arange(time/dt) * dt

    fig, ax = plt.subplots(figsize = [12,6])
    for i in range (L**2):
        lat_point_evolution = time_series[:,i]
        
        ax.plot(times, lat_point_evolution)
    ax.set_xlabel('t')
    ax.set_ylabel('lattice points evolution')
    ax.set_title('lattice points evolution')
    ax.grid(True, ls="--", lw=1.2)
    plt.show()

def temporal_max_average(lattice : Lattice_site, time: float) -> np.ndarray :
    """
    Take the lattice_site class and computes ndarray of the average of the field at each lattice point
    """
    L = lattice.lat_size
    dt = lattice.dt
    time_series = abs(np.asarray(lattice.time_series)) #shape = (time/dt, L*L)
    
    lat_points_temporal_average = np.asarray([max_average(lattice, time, index = i) 
                                              for i in range (1, len(time_series))])
    
    #print(time_series_3D[].shape)
    
    return lat_points_temporal_average


def gaussian_wave_2D(L, x0=None, y0=None, sigma=2.0, amplitude=1.0):
    """

    2D Gaussian wave on L x L lattice.
    (x0, y0) : centre position
    sigma    : width

    """


    x0 = (L - 1) / 2 if x0 is None else x0
    y0 = (L - 1) / 2 if y0 is None else y0

    x = np.arange(L)
    X, Y = np.meshgrid(x, x)          # X[i, j] = j, Y[i, j] = i

    return amplitude * np.exp(-((X - x0)**2 + (Y - y0)**2) / (2 * sigma**2))


def _field_distribution_1D (lattice : Lattice_site, time: float, level: int) -> np.ndarray :
    """
    Investigate the distribution in 1D at a certain level of the lattice, vertically or horizontally
    """

    L = lattice.lat_size
    dt = lattice.dt
    time_series = abs(np.asarray(lattice.time_series))
    pos_1D_vertical = []
    pos_1D_horizontal = []


    for pos_2D in time_series :
        pos_2D = pos_2D.reshape(L,L)
        pos_1D_horizontal.append(pos_2D[level])
        pos_1D_vertical.append(pos_2D.T[level])


    return pos_1D_horizontal, pos_1D_vertical
