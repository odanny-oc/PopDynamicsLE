import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from kftpopdynamics.lattice_class import Lattice_site

np.random.seed(40)

# Number ** of lattice sites, must be a square number

L = 20**2
J = 0.5

# Hopping matrix
J_hop = J*(np.ones((L,L)) - np.eye(L))

# Intial random field configurations
X = np.random.rand(L)

# Intial random velocity field configurations
V = np.zeros_like(X)

# Per site energy offset
energy = np.random.default_rng().random(L)

# Per site dissapation 
diss = np.random.default_rng().random(L)
diss = np.zeros_like(X)

lattice = Lattice_site(positions=X, velocities=V, energy=energy, hop=J_hop, dissapation=diss)
