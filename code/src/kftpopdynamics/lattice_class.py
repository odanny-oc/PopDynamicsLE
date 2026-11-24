from typing import Callable, Literal
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


class Lattice_site():
    """
    Lattice model for population movement.

    Takes initial positions and velocity field configurations, and evolves them to requested time by Langevin equation derived from the Keldysh formulism of the Bose-Hubbard model
    """


    def __init__(self, positions: np.ndarray, velocities: np.ndarray, energy: Callable[[np.ndarray]], hop: Callable[[np.ndarray]], chemical_pot: float, dissapation: np.ndarray, noise: np.ndarray):

        self.pos = positions
        self.energy = energy(self.pos)
        self.vel = velocities 
        self.hop = hop(self.pos)
        self.dv = np.zeros_like(velocities)
        self.diss = dissapation
        self.noise = noise
        self.chemical_pot = chemical_pot

        self.lat_size = int(np.sqrt(len(self.pos)))
        self.lat_points = len(self.pos)

        self.matrix = - ( self.chemical_pot * (np.diag(np.ones_like(self.energy))) + self.hop + np.diag(self.energy))


    def evolve(self, time: float, dt: float = 0.01):
        dV = self.dv.copy()
        self.time = time

        steps = int(time / dt)

        for n in range(steps):
            dV = (( self.chemical_pot**2 * (self.energy + self.chemical_pot) * self.pos + self.chemical_pot**2 * (self.hop @ self.pos) - self.diss * self.vel) * dt - (self.hop @ self.dv)) /(self.energy - self.chemical_pot)

            self.dv = dV.copy()
            self.vel += self.dv

            # Add stochastic noise
            self.vel += np.sqrt(2 * self.noise * dt) * np.random.normal(size=self.lat_points)

            self.pos += self.vel * dt

            # Normalise amount of intramigration, later adding birth and death to change the population
            # self.pos /= sum(self.pos)


    def plot(self, ax: plt.axes.Axes):

        pos_lat = self.pos.reshape(self.lat_size, self.lat_size)

        ax.set_xlabel(r"$\sum_i X_i = $" + f"{1/2 * sum(self.pos):.2f}")

        ax.set_ylabel(r"Y")

        ax.imshow(pos_lat)


    def animate_lattice(self, time : float = 100, dt: float = 0.01, method: Callable | None = None):

        steps = int(time/dt)
        
        fig, ax = plt.subplots()

        ax.set_title(f"{self.lat_points} Sites, Time = {time}")

        method = method if method is not None else self.evolve

        def update_data(frame, method: Callable = method):
                self.plot(ax=ax)
                method(dt, dt)

        ani = FuncAnimation(
                fig=fig,
                func=update_data,
                frames = steps,
                interval = 40,
                )

        return fig, ani


    def _test_evolve(self, time: float, dt: float = 0.01):
        dV = self.dv.copy()
        self.time = time

        steps = int(time / dt)

        for n in range(steps):
            for ind in range(len(self.pos)):
                dV[ind] = (((self.energy[ind] * self.pos[ind])
                  # Vertical Hopping Pos
                  + (self.hop[(ind+1) % self.lat_points, ind] * self.pos[(ind + self.lat_size) % self.lat_points] + self.hop[(ind-1) % self.lat_points, ind] * self.pos[(ind - self.lat_size) % self.lat_points])
                  # Horizontal Hopping Pos
                  + (self.hop[ind, (ind+1) % self.lat_points] * self.pos[(ind+1) % self.lat_points] + self.hop[ind, (ind-1) % self.lat_points] * self.pos[(ind - 1) % self.lat_points])
                  # Dissapation
                  - self.diss[ind] * self.vel[ind]) * dt
                  # Vertical Hopping Acc
                  + (self.hop[(ind+1) % self.lat_points, ind] * self.dv[(ind + self.lat_size) % self.lat_points] + self.hop[(ind-1) % self.lat_points, ind] * self.dv[(ind - self.lat_size) % self.lat_points])
                  # Horizontal Hopping Acc
                  + (self.hop[ind, (ind+1) % self.lat_points] * self.dv[(ind+1) % self.lat_points] + self.hop[ind, (ind-1) % self.lat_points] * self.dv[(ind - 1) % self.lat_points])
                 )/(2 + self.energy[ind])


            self.dv = dV.copy()
            self.vel += self.dv

            # Add stochastic noise
            self.vel += np.sqrt(2 * self.noise * dt) * np.random.normal(self.lat_points)

            self.pos += self.vel * dt

            # Normalise amount of intramigration, later adding birth and death to change the population
            self.pos /= sum(self.pos)

    def _evolve_mat(self, time: float, dt: float = 0.01):
        dV = self.dv.copy()
        self.time = time

        steps = int(time / dt)

        for n in range(steps):
            dV = - (self.matrix @ (self.matrix @ self.pos) - self.diss * self.matrix @ self.vel) * dt

            self.dv = dV.copy()
            self.vel += self.dv

            # Add stochastic noise
            self.vel += np.sqrt(2 * self.noise * dt) * np.random.normal(size=self.lat_points)

            self.pos += self.vel * dt
