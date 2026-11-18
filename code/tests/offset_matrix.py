import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from kftpopdynamics.lattice_class import Lattice_site
from matplotlib.animation import FuncAnimation


np.random.seed(40)

# Number ** of lattice sites, must be a square number

L = 20**2
J = 0

# Hopping matrix
J_hop = J*(np.ones((L,L)) - np.eye(L))

# Intial random field configurations
X = np.random.rand(L)

# Intial random velocity field configurations
V = np.zeros_like(X)

# Per site energy offset
energy = np.tile([1,0], int(L/2))

# Per site dissapation 
# diss = np.random.default_rng().random(L)
diss = np.zeros_like(X)

lattice = Lattice_site(positions=X, velocities=V, energy=energy, hop=J_hop, dissapation=diss)


def animate_lattice(config: Lattice_site, time : float = 100, dt: float = 0.01):

        steps = int(time/dt)
        
        fig, ax = plt.subplots()

        ax.set_title(f"{config.lat_size**2} Sites, Time = {time}")

        def update_data(frame):
                config.plot(ax=ax)
                config.evolve(dt*frame, dt)

        ani = FuncAnimation(
                fig=fig,
                func=update_data,
                frames = steps,
                interval = 40,
                )

        return fig, ani

fig, ani = animate_lattice(lattice, time=10, dt=0.1)

ani.save("offset.mp4", writer="ffmpeg", fps=30, dpi=150)
