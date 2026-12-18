import numpy as np  # ruff: ignore[undocumented-public-module]
import scipy as sp
import time
from matplotlib import pyplot as plt

from ising_setup_numba import IsingSystem

rng = np.random.default_rng(1925345)

# See what happens
temperature = 1
edge_length = 1000

# compute `iteration_number` times at T = 1J for 1D system

# use metropolis function
a = IsingSystem((edge_length,), rng)
iteration_number = np.int_(a.SIZE * 100)

initial_E = a.calculate_energy()
initial_M = a.calculate_magnetisation()

fig_e, ax_e = plt.subplots()
fig_m, ax_m = plt.subplots()

e, m = a.metropolis(temperature, iteration_number).T

e = (e.cumsum() + initial_E) / a.SIZE
m = abs((m.cumsum() + initial_M) / a.SIZE)
t = np.arange(1, iteration_number + 1)

ax_e.plot(t, e, label="metropolis")
ax_m.plot(t, m, label="metropolis")

# use metropolis_checkall function
b = IsingSystem((edge_length,), rng)

initial_E = b.calculate_energy()
initial_M = b.calculate_magnetisation()

e, m = b.metropolis_finite(temperature, iteration_number).T

e = (e.cumsum() + initial_E) / b.SIZE
m = abs((m.cumsum() + initial_M) / b.SIZE)
t = np.arange(1, iteration_number + 1)

ax_e.plot(t, e, label="metropolis_checkall")
ax_m.plot(t, m, label="metropolis_checkall")

ax_e.set_title(f"Energy of 1-d system over time at T = {temperature}J "
               "for metropolis function")
ax_e.set_xlabel("Iterations")
ax_e.set_ylabel(r"e ($\frac{E}{N}$) / J")
ax_e.legend()

ax_m.set_title(f"<s> of 1-d system over time at T = {temperature}J"
               " for metropolis function")
ax_m.set_xlabel("Iterations")
ax_m.set_ylabel(r"m ($\frac{M}{N}$)")
ax_m.legend()
plt.show()

a.metropolis_proportional(1, 2)  # to make sure it is compiled

# -------------- now 2d system
edge_length = 10

# how many iterations / size since moving average changed?
# run more than once to account for randomness
test_temperatures = np.linspace(0.8, 1, 5)
for i in range(3):
    rng = np.random.default_rng(1925345 - i)
    for temperature in test_temperatures:
        a = IsingSystem((edge_length, edge_length), rng)
        b = IsingSystem((edge_length, edge_length), rng)
        c = IsingSystem((edge_length, edge_length), rng)
        
        iteration_number = np.int_(a.SIZE * 200)

        fig_e, ax_e = plt.subplots()
        fig_m, ax_m = plt.subplots()

        initial_E = a.calculate_energy()
        initial_M = a.calculate_magnetisation()

        before = time.time()
        e, m = a.metropolis(temperature, iteration_number).T
        after = time.time()

        e = (e.cumsum() + initial_E) / a.SIZE
        m = abs((m.cumsum() + initial_M) / a.SIZE)
        t = np.arange(1, iteration_number + 1) / a.SIZE

        ax_e.plot(t, e, label=f"metropolis, t={after - before}")
        ax_m.plot(t, m, label=f"metropolis, t={after - before}")

        initial_E = initial_M = e = m = t = 0

        # use metropolis_finite function

        initial_E = b.calculate_energy()
        initial_M = b.calculate_magnetisation()

        before = time.time()
        e, m = b.metropolis_finite(temperature, iteration_number).T
        after = time.time()

        e = (e.cumsum() + initial_E) / b.SIZE
        m = abs((m.cumsum() + initial_M) / b.SIZE)
        t = np.arange(1, iteration_number + 1) / b.SIZE
        
        ax_e.plot(t, e, label=f"metropolis_finite, t={after - before}")
        ax_m.plot(t, m, label=f"metropolis_finite, t={after - before}")

        initial_E = initial_M = e = m = t = 0

        # use metropolis_proportional function

        initial_E = c.calculate_energy()
        initial_M = c.calculate_magnetisation()

        before = time.time()
        e, m = c.metropolis_proportional(temperature, iteration_number).T
        after = time.time()

        e = (e.cumsum() + initial_E) / c.SIZE
        m = abs((m.cumsum() + initial_M) / c.SIZE)
        t = np.arange(1, iteration_number + 1) / c.SIZE

        ax_e.plot(t, e, label=f"metropolis_proportional, t={after - before}")
        ax_m.plot(t, m, label=f"metropolis_proportional, t={after - before}")

        initial_E = initial_M = e = m = t = 0

        ax_e.set_title(f"Energy/size of 2-d system over iterations at T={temperature}J")
        ax_e.set_xlabel("Iterations / size")
        ax_e.set_ylabel(r"e ($\frac{E}{N}$) / J")
        ax_e.legend()

        ax_m.set_title(f"M/size of 2-d system over iterations at T={temperature}J")
        ax_m.set_xlabel("Iterations / size")
        ax_m.set_ylabel(r"m ($\frac{M}{N}$)")
        ax_m.legend()
        fig_e.savefig(f"data/alg_compare/2d_{edge_length}_T"
                      f"{temperature:.2f}_e_{i + 1}_test2.svg",
                      format="svg")
        fig_m.savefig(f"data/alg_compare/2d_{edge_length}_T"
                      f"{temperature:.2f}_m_{i + 1}_test2.svg",
                      format="svg")
        print(temperature)
        plt.close(fig_e)
        plt.close(fig_m)
