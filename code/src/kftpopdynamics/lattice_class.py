from typing import Callable, Literal
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
import scipy


class Lattice_site():

    """
    Lattice model for population movement.

    Takes initial positions and velocity field configurations, and evolves them to requested time by Langevin equation derived from the Keldysh formulism of the Bose-Hubbard model
    """


    def __init__(self, positions: np.ndarray, velocities: np.ndarray, energy: Callable[[np.ndarray], np.ndarray] | np.ndarray, hop: Callable[[np.ndarray], np.ndarray] | np.ndarray, chemical_pot: float, dissapation: np.ndarray, noise: np.ndarray):

        self.pos = positions
        self.vel = velocities 
        self.energy = energy
        self.hop = hop
        self.dv = np.zeros_like(velocities)
        self.diss = dissapation
        self.noise = noise
        self.chemical_pot = chemical_pot

        # Check if energy is a function on X
        self._static = not (callable(energy) or callable(hop))

        self.lat_size = int(np.sqrt(len(self.pos)))
        self.lat_points = len(self.pos)

        if self._static:
            self.M = self.matrix()
            self.M2 = self.M @ self.M
        

            N = self.lat_points
            A = self.M
            zero_matrix = np.zeros_like(A)
            self.block_matrix = np.block([[zero_matrix, np.eye(N)], # Build the matrix
                          [-A @ A, -A @ np.diag(self.diss)]])
            self.exp =  scipy.linalg.expm(self.block_matrix * 0.01) # Derive the exponential of the matrix

    def _eval(self, f):
        return f(self.pos) if callable(f) else f


    def matrix(self, pos=None):
        pos = self.pos if pos is None else pos
        E = self._eval(self.energy)
        H = self._eval(self.hop)
        return -(H + np.diag(E + self.chemical_pot))


    def evolve(self, time, dt=0.01):
        steps = int(time / dt)
        noise_amp = np.sqrt(2 * self.noise * dt)


        for _ in range(steps):
            if self._static:
                force = - self.M2 @ self.pos - self.diss * (self.M @ self.vel)

            else:
                M = self.matrix()
                # delta_inverse = np.linalg.inv(self.matrix(self.pos + ))
                force = - M @ (M @ self.pos) - self.diss * (M @ self.vel)

            self.vel += force * dt
            self.vel += noise_amp * np.random.normal(size=self.lat_points)
            self.pos += self.vel * dt


    def plot(self, ax: plt.axes.Axes):

        pos_lat = self.pos.reshape(self.lat_size, self.lat_size)

        ax.set_xlabel(r"$\sum_i X_i = $" + f"{sum(self.pos):.2f}")

        ax.set_ylabel(r"Y")

        ax.imshow(pos_lat)


    def animate_lattice(self, time : float = 10, dt: float = 0.01, method: Callable | None = None):

        steps = int(time/dt)
        
        fig, ax = plt.subplots()

        ax.set_title(f"{self.lat_points} Sites, Time = {time}")

        method = method if method is not None else self.evolve

        im = ax.imshow(self.pos.reshape(self.lat_size, self.lat_size))
        cbar = fig.colorbar(im, ax=ax, label="X")
        ax.set_ylabel("Y")

        def update_data(frame, method: Callable = method):
            method(dt, dt)
            im.set_data(self.pos.reshape(self.lat_size, self.lat_size))
            im.autoscale()
            ax.set_xlabel(r"$\sum_i X_i = $" + f"{self.pos.sum():.2f}")
            return im,


        ani = FuncAnimation(
                fig=fig,
                func=update_data,
                frames = steps,
                interval = 40,
                )

        return fig, ani
