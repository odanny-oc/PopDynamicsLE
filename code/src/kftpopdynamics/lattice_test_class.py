import numpy as np
from kftpopdynamics.lattice_class import Lattice_site


class Test_Lattice(Lattice_site):

    def __init__(self, base: Lattice_site, extra=None):
            super().__init__(base.x, y=base.y)
            self.extra = extra


    def _evolve_by_index(self, time: float, dt: float = 0.01):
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


    def _evolve_approx_scheme(self, time: float, dt: float = 0.01):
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

