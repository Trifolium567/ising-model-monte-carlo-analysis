import numpy as np  # ruff: ignore[undocumented-public-module]
import os
import imageio.v3 as iio
import scipy as sp
import time
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation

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

data, _ = a.metropolis(temperature, iteration_number)
e, m = data.T

e = (e.cumsum() + initial_E) / a.SIZE
m = abs((m.cumsum() + initial_M) / a.SIZE)
t = np.arange(1, iteration_number + 1)

ax_e.plot(t, e, label="metropolis")
ax_m.plot(t, m, label="metropolis")

# use metropolis_checkall function
b = IsingSystem((edge_length,), rng)

initial_E = b.calculate_energy()
initial_M = b.calculate_magnetisation()

data, _ = b.metropolis_finite(temperature, iteration_number)
e, m = data.T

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

# %%
# -------------- now 2d system
edge_length = 50

# how many iterations / size since moving average changed?
# run more than once to account for randomness
broken_out = False
test_temperatures = np.linspace(0.8, 1, 5)
for i in range(3):
    rng = np.random.default_rng(1925345 - i)
    for temperature in test_temperatures:
        a = IsingSystem((edge_length, edge_length), rng)
        b = IsingSystem((edge_length, edge_length), rng)
        c = IsingSystem((edge_length, edge_length), rng)

        iteration_number = np.int_(a.SIZE * 20)

        fig_e, ax_e = plt.subplots()
        fig_m, ax_m = plt.subplots()

        initial_E = a.calculate_energy()
        initial_M = a.calculate_magnetisation()

        if i == 0 and temperature == 0.8:
            initial_system_metr = a.system_array.copy()

        before = time.time()
        data, _ = a.metropolis(temperature, iteration_number)
        after = time.time()
        e, m = data.T

        e = (e.cumsum() + initial_E) / a.SIZE
        m = abs((m.cumsum() + initial_M) / a.SIZE)
        t = np.arange(1, iteration_number + 1) / a.SIZE

        if i == 0 and temperature == 0.8:
            e_gif_metr = e.copy()
            m_gif_metr = m.copy()
            t_gif_metr = t.copy()
            flipped_spins_metr = _.copy()
            broken_out = True

        ax_e.plot(t, e, label=f"metropolis, t={after - before}")
        ax_m.plot(t, m, label=f"metropolis, t={after - before}")

        initial_E = initial_M = e = m = t = 0

        # use metropolis_finite function

        initial_E = b.calculate_energy()
        initial_M = b.calculate_magnetisation()

        before = time.time()
        data, _ = b.metropolis_finite(temperature, iteration_number)
        after = time.time()
        e, m = data.T

        e = (e.cumsum() + initial_E) / b.SIZE
        m = abs((m.cumsum() + initial_M) / b.SIZE)
        t = np.arange(1, iteration_number + 1) / b.SIZE
        
        ax_e.plot(t, e, label=f"metropolis_finite, t={after - before}")
        ax_m.plot(t, m, label=f"metropolis_finite, t={after - before}")

        initial_E = initial_M = e = m = t = 0

        # use metropolis_proportional function

        initial_E = c.calculate_energy()
        initial_M = c.calculate_magnetisation()

        if i == 0 and temperature == 0.8:
            initial_system_metr_prop = c.system_array.copy()

        before = time.time()
        data, _ = c.metropolis_proportional(temperature, iteration_number)
        after = time.time()
        e, m = data.T

        e = (e.cumsum() + initial_E) / c.SIZE
        m = abs((m.cumsum() + initial_M) / c.SIZE)
        t = np.arange(1, iteration_number + 1) / c.SIZE
        
        if i == 0 and temperature == 0.8:
            e_gif_metr_prop = e.copy()
            m_gif_metr_prop = m.copy()
            t_gif_metr_prop = t.copy()
            flipped_spins_metr_prop = _.copy()
            broken_out = True
            # break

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
        # fig_e.savefig(f"data/alg_compare/2d_{edge_length}_T"
        #               f"{temperature:.2f}_e_{i + 1}_test2.svg",
        #               format="svg")
        # fig_m.savefig(f"data/alg_compare/2d_{edge_length}_T"
        #               f"{temperature:.2f}_m_{i + 1}_test2.svg",
        #               format="svg")
        print(temperature)
        fig_e.clear()
        fig_m.clear()
        plt.close(fig_e)
        plt.close(fig_m)
    if broken_out:
        break


# %%
system_shape = tuple(c.SHAPE)
fig_e.clear()
fig_m.clear()
plt.close(fig_e)
plt.close(fig_m)

fig, axes = plt.subplot_mosaic([["e"], ["m"], ["system"]],
                               height_ratios=[2, 2, 5],
                               width_ratios=[1])


e_line = axes["e"].plot([], [])[0]
m_line = axes["m"].plot([], [])[0]

axes["e"].set_xlim(0, iteration_number + 1)  # ty: ignore[invalid-argument-type]
axes["m"].set_xlim(0, iteration_number + 1)  # ty: ignore[invalid-argument-type]
axes["e"].set_ylabel("e")
axes["m"].set_ylabel("m")
skip_iterations = 50
fps = np.floor(iteration_number / 20 / skip_iterations)
systems_array = np.zeros((iteration_number + 1, c.SIZE))

systems_array[0] = initial_system_metr

for i in range(1, iteration_number + 1):
    initial_system_metr[flipped_spins_metr[i - 1]] *= -1
    systems_array[i] = initial_system_metr


def animate(i):
    print(i, end="\r")
    i *= skip_iterations
    axes["system"].clear()
    axes["e"].clear()
    axes["m"].clear()
    axes["e"].set_ylabel("e")
    axes["m"].set_ylabel("m")
    e_line = axes["e"].plot(t_gif_metr[0:i + 1], e_gif_metr[0:i + 1])[0]
    m_line = axes["m"].plot(t_gif_metr[0:i + 1], m_gif_metr[0:i + 1])[0]
    image = axes["system"].imshow(systems_array[i].reshape(system_shape))
    return [e_line, m_line, image]


anim = FuncAnimation(fig, animate,
                     frames=range(int(np.floor(iteration_number / skip_iterations))),
                     interval=1 / fps)

anim.save("metr.mp4", fps=fps)
plt.show()
print("Done")

# %%
