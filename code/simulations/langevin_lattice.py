import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

np.random.seed(40)


class Lattice_site():
    def __init__(self, positions: np.ndarray, velocities: np.ndarray, energy: np.ndarray, hop: np.ndarray, dissapation: np.ndarray, noise: np.ndarray = np.zeros(1)):
        """
        Lattice model for population movement.

        Takes initial positions and velocity field configurations, and evolves them to requested time by Langevin equation derived from the Keldysh formulism of the Bose-Hubbard model
        """
        self.energy = energy 
        self.pos = positions 
        self.vel = velocities 
        self.hop = hop
        self.dv = np.zeros_like(V)
        self.diss = dissapation
        self.noise = noise

        self.lat_size = int(np.sqrt(len(self.pos)))
        self.lat_points = len(self.pos)

    def evolve(self, time: float, dt: float = 0.01):
        X = self.pos.copy()
        dV = self.dv.copy()
        self.time = time

        steps = int(time / dt)

        for n in range(steps):
            for ind in range(len(self.pos)):
                dV[ind] = (((self.energy[ind] * self.pos[ind]) + (self.hop[(ind+1) % self.lat_points, ind] * self.pos[(ind+1) % self.lat_points] + self.hop[(ind-1) % self.lat_points, ind] * self.pos[(ind - 1) % self.lat_points]) - self.diss[ind] * self.vel[ind]) * dt - (self.hop[(ind+1) % self.lat_points, ind] * self.dv[(ind+1) % self.lat_points] + self.hop[(ind-1) % self.lat_points, ind] * self.dv[(ind-1) % self.lat_points]))/(2 + self.energy[ind])

            self.dv = dV.copy()
            self.vel += self.dv
            self.pos += self.vel * dt


    def plot(self, ax: plt.axes.Axes):

        pos_lat = self.pos.reshape(self.lat_size, self.lat_size)

        ax.imshow(pos_lat)
