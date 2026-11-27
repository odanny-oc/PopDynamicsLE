from typing import Callable, Literal
from warnings import warn
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
import scipy


class Lattice_site:
    """
    Lattice model for population movement.

    Takes initial lattice field and velocity field configurations, and evolves them to requested time by Langevin equation derived from the Keldysh formulism of the Bose-Hubbard model

    ------------------------------------------------------------------------------------
    Inputs:
        positions: ndarray      Initial states of the lattice fields.

        velocities: ndarray     Initial velocities of the lattice fields.

        energy: ndarray         Energy profile of lattice. Offset for each lattice point.

        hop: ndarray            Hopping matrix for lattice. (Symmetric nearest neighbour).

        chemical_pot: float     Chemical potential of the system

        dissapation: ndarray    Dissapation per lattice site

        noise: float            Stength of stochastic white noise
        
    ------------------------------------------------------------------------------------
    """

    def __init__(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        energy: np.ndarray,
        hop: np.ndarray,
        chemical_pot: float,
        dissapation: np.ndarray,
        noise: np.ndarray,
    ):

        self.pos = positions
        self.vel = velocities
        self.energy = energy
        self.hop = hop
        self.diss = dissapation
        self.noise = noise
        self.chemical_pot = chemical_pot

        # Initialised with no acceleration
        self.dv = np.zeros_like(velocities)

        # Check that the energy matrix is positive definite (number of nearest neighbours * J > - mu - epsilon_max)
        check = -4 * np.max(self.hop) - np.max(self.energy) - self.chemical_pot

        if check < 0:
            warn(f"""
                 Energy matrix is not positive definite. Check values of J, E, and mu. \n
                 -4J - E - mu > 0 \n
                 -4 {np.max(self.hop)} - {np.max(self.energy)} - {self.chemical_pot} = {-4 * np.max(self.hop) - np.max(self.energy) - self.chemical_pot}
                 """)

        self.lat_size = int(np.sqrt(len(self.pos)))
        self.lat_points = len(self.pos)

        self.M = self.matrix()
        self.M2 = self.M @ self.M


    def matrix(self, pos=None):
        """
        Define energy matrix
        """
        pos = self.pos if pos is None else pos
        E = self.energy
        H = self.hop
        return -(H + np.diag(E + self.chemical_pot))


    def evolve(self, time: float, dt: float = 0.01):
        """
        Evolve every field at once with matrix equation
        -----------------------------------------------
            X'' = - A^2 X - A Gamma X' + A Sigma(t)  
        -----------------------------------------------
        with Euler implicit method.
        
        time: float         Time to evolve to.
        dt: float           Time step to evolve in.

        """


        steps = int(time / dt)
        # Noise amplitude based on <sigma sigma> = 2T delta(t-t')
        noise_amp = np.sqrt(2 * self.noise * dt)


        # Evolution loop
        for _ in range(steps):
            force = (
                -self.M2 @ self.pos
                - self.M @ (self.diss * self.vel)
                + self.M @ (noise_amp * np.random.normal(size=self.lat_points))
            )

            self.vel += force * dt
            self.pos += self.vel * dt


    def plot(self, ax: plt.axes.Axes):
        """
        Plot position on L x L lattice grid
        """

        pos_lat = self.pos.reshape(self.lat_size, self.lat_size)

        ax.set_xlabel(r"$\sum_i X_i = $" + f"{sum(self.pos):.2f}")

        ax.set_ylabel(r"Y")

        ax.imshow(pos_lat, origin="lower")


    def energy_profile(
        self, ax: plt.axes.Axes, mode: Literal["imshow", "contour"] = "contour"
    ):
        """
        Plot energy landscape on L x L position grid like mountain map.
        """

        energy_lat = self.energy.reshape(self.lat_size, self.lat_size)

        ax.set_xlabel(r"$X$")

        ax.set_ylabel(r"$Y$")

        if mode == "imshow":
            im = ax.imshow(energy_lat, origin="lower")
            cbar = ax.figure.colorbar(im, ax=ax, label="E")

        elif mode == "contour":
            step = max(self.energy) / 10
            cont = ax.contourf(
                energy_lat, levels=np.arange(min(self.energy), max(self.energy), step),
                edgecolors = 'k',
                linewidth = 0.01,
                cmap = "afmhot"
            )
            ax.set_aspect("equal")
            cbar = ax.figure.colorbar(cont, ax=ax, label="E")

        ax.set_title("Energy profile of lattice (Landscape)")


    def animate_lattice(
        self, time: float = 10, dt: float = 0.01, method: Callable | None = None
    ):
        """
        Animate lattice position from initial to time passed.
        """

        steps = int(time / dt)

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
            return (im,)

        ani = FuncAnimation(
            fig=fig,
            func=update_data,
            frames=steps,
            interval=40,
        )

        return fig, ani
