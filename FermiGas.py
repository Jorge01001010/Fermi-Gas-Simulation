import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider


class FermiGas:
    def __init__(self):
        
        self.level_count = 100 # Energy Levels 
        self.particle_count = 45 # Initial Particles
        self.kT = 22.0 # Initial temperature

        self.levels = np.arange(self.level_count) # Arrange of Energy Levels

        #Initial system state
        self.state = np.zeros(self.level_count, dtype=bool) # Energy Levels empty
        self.state[:self.particle_count] = True # All particles initiates with the same probability


        self.occupancy_total = np.zeros(self.level_count)
        self.sample_count = 0


        # Plot elements
        self.fig, self.ax = plt.subplots(figsize=(10, 7))
        plt.subplots_adjust(bottom=0.25)

        self.bars = self.ax.bar(self.levels, np.zeros(self.level_count), alpha=0.6)
        self.dots = self.ax.scatter([], [], color="red", zorder=2)
        self.theory, = self.ax.plot([], [], "r--", linewidth=2)

        self.ax.set(xlim=(-1, self.level_count), ylim=(0, 1.2),
                    xlabel="Energy Level", ylabel="Occupancy Probability",
                    title="Fermi-Dirac Simulation")
        self.ax.legend([self.bars, self.dots, self.theory],
                       ["Average", "Instantaneous", "Theory"])

        
        # Sliders *============0---------------*
        temp_ax = plt.axes([0.25, 0.1, 0.65, 0.03])
        count_ax = plt.axes([0.25, 0.05, 0.65, 0.03])
        
        self.temp_slider = Slider(temp_ax, "Temp (kT)", 0.1, 100,
                                  valinit=self.kT, valstep=0.1)
        self.count_slider = Slider(count_ax, "Particles", 5, 100,
                                   valinit=self.particle_count, valstep=1)
        self.temp_slider.on_changed(self.change_temperature)
        self.count_slider.on_changed(self.change_particle_count)

    def reset_average(self): # Displayed average starts fresh for the new settings like Temperature
        self.occupancy_total.fill(0)
        self.sample_count = 0

    def change_temperature(self, value): # New temperature when the slider change
        self.kT = value
        self.reset_average()

    def change_particle_count(self, value): # Update particles when the slider change
        self.particle_count = int(value)
        self.state.fill(False)
        self.state[:self.particle_count] = True
        self.reset_average()

    def step(self): # Simulation
        for _ in range(200):
            occupied = np.flatnonzero(self.state)
            old = np.random.choice(occupied)
            new = np.random.randint(self.level_count)

            # Pauli Exclusion Principle check
            if self.state[new] and new != old:
                continue

            energy_change = new - old
            if energy_change <= 0 or np.random.random() < np.exp(-energy_change / self.kT):
                self.state[old] = False
                self.state[new] = True

        self.occupancy_total += self.state
        self.sample_count += 1

    def theory_curve(self): # Theorical curve
        low, high = -10, self.level_count + 10
        for _ in range(20):
            chemical_potential = (low + high) / 2
            predicted_count = np.sum(1 / (np.exp(
                (self.levels - chemical_potential) / self.kT) + 1))
            if predicted_count > self.particle_count:
                high = chemical_potential
            else:
                low = chemical_potential

        return 1 / (np.exp((self.levels - chemical_potential) / self.kT) + 1)

    def animate(self, _frame):
        self.step()
        average = self.occupancy_total / max(1, self.sample_count)
        for bar, value in zip(self.bars, average):
            bar.set_height(value)

        occupied = np.flatnonzero(self.state)
        self.dots.set_offsets(np.column_stack((occupied, np.full(len(occupied), 0.5))))
        self.theory.set_data(self.levels, self.theory_curve())
        return [*self.bars, self.dots, self.theory]


if __name__ == "__main__":
    simulation = FermiGas()
    animation = FuncAnimation(simulation.fig, simulation.animate,
                              interval=50, blit=True)
    plt.show()
