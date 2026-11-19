from typing import Callable, Literal
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


class Lattice_site():
    """
    Lattice model for population movement.

    Takes initial positions and velocity field configurations, and evolves them to requested time by Langevin equation derived from the Keldysh formulism of the Bose-Hubbard model
    """


    def __init__(self, positions: np.ndarray, velocities: np.ndarray, energy: Callable[np.ndarray], hop: Callable[np.ndarray], dissapation: np.ndarray, noise: np.ndarray):
        self.pos = positions 
        self.energy = energy(self.pos)
        self.vel = velocities 
        self.hop = hop(self.pos)
        self.dv = np.zeros_like(velocities)
        self.diss = dissapation
        self.noise = noise

        self.lat_size = int(np.sqrt(len(self.pos)))
        self.lat_points = len(self.pos)

    def evolve(self, time: float, dt: float = 0.01):
        dV = self.dv.copy()
        self.time = time

        steps = int(time / dt)

        for n in range(steps):
            dV = ((self.energy * self.pos) + (self.hop @ self.pos) - self.diss * self.vel) * dt + (self.hop @ self.dv) /(2 + self.energy)

            self.dv = dV.copy()
            self.vel += self.dv

            # Add stochastic noise
            self.vel += np.sqrt(2 * self.noise * dt) * np.random.normal(self.lat_points)

            self.pos += self.vel * dt

            # Normalise amount of intramigration, later adding birth and death to change the population
            self.pos /= sum(self.pos)


    def plot(self, ax: plt.axes.Axes):

        pos_lat = self.pos.reshape(self.lat_size, self.lat_size)

        ax.set_xlabel(r"X $\sum_i X_i(t) = $" + f"{sum(self.pos):.2f}")
        ax.set_ylabel(r"Y")

        ax.imshow(pos_lat)


    def animate_lattice(self, time : float = 100, dt: float = 0.01):

        steps = int(time/dt)
        
        fig, ax = plt.subplots()

        ax.set_title(f"{self.lat_points} Sites, Time = {time}")

        def update_data(frame):
                self.plot(ax=ax)
                self.evolve(dt, dt)

        ani = FuncAnimation(
                fig=fig,
                func=update_data,
                frames = steps,
                interval = 40,
                )

        return fig, ani
