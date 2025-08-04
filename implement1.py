import csv
import math
from itertools import chain

def lcm(a, b):
    return a * b // math.gcd(a, b)

def compute_hyperperiod(periods):
    h = 1
    for p in periods:
        h = lcm(h, p)
    return h

def generate_deadlines(periods, hyperperiod):
    deadlines = set()
    for p in periods:
        deadline = p
        while deadline <= hyperperiod:
            deadlines.add(deadline)
            deadline += p
    deadlines.add(0)
    deadlines.add(hyperperiod)
    return sorted(deadlines)

def compute_time_slices(deadlines):
    return list(zip(deadlines[:-1], deadlines[1:]))

def read_input_csv(filename):
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        data = list(reader)
    # First line is Emax for each core
    emax = list(map(float, data[0]))
    # Remaining lines are tasks
    tasks = []
    for row in data[1:]:
        period = int(row[0])
        criticality = float(row[1])
        num_cores = (len(row) - 2) // 2  # Each core has util and energy
        utils = list(map(float, row[2:2+num_cores]))
        energies = list(map(float, row[2+num_cores:2+2*num_cores]))
        tasks.append( (period, criticality, utils, energies) )
    return emax, tasks

class QATEScheduler:
    def __init__(self, emax, tasks):
        self.emax = emax
        self.tasks = tasks
        self.num_tasks = len(tasks)
        self.num_cores = len(emax)
        periods = [task[0] for task in tasks]
        self.hyperperiod = compute_hyperperiod(periods)
        self.deadlines = generate_deadlines(periods, self.hyperperiod)
        self.time_slices = compute_time_slices(self.deadlines)
        self.schedule = {j: [] for j in range(self.num_cores)}
        # Reward parameters
        self.alpha = 0.4
        self.beta = 0.4
        self.gamma = 0.2
        self.epsilon = 0.1

    def calculate_rewards(self, ts_start):
        rewards = []
        for i, task in enumerate(self.tasks):
            Ti, Ci, utils, energies = task
            # Deadline urgency
            urgency = 1.0 / (Ti - ts_start + self.epsilon)
            # Criticality
            criticality = Ci
            # Energy efficiency: 1 - min(Ei,j / Emax_j)
            min_energy_ratio = min( (energies[j]/self.emax[j] for j in range(self.num_cores)) )
            energy_efficiency = 1.0 - min_energy_ratio
            # Compute reward
            Ri = self.alpha * urgency + self.beta * criticality + self.gamma * energy_efficiency
            rewards.append( (i, Ri) )
        # Sort tasks by descending reward
        rewards.sort(key=lambda x: -x[1])
        return rewards

    def allocate_non_migrate(self, sorted_tasks, ts_start, ts_end):
        ts_length = ts_end - ts_start
        am = [[0.0 for _ in range(self.num_cores)] for _ in range(self.num_tasks)]
        current_util = [0.0 for _ in range(self.num_cores)]
        current_energy = [0.0 for _ in range(self.num_cores)]
        remaining_tasks = []

        for task_idx, _ in sorted_tasks:
            Ti, Ci, utils, energies = self.tasks[task_idx]
            best_core = None
            # Order cores by energy efficiency for this task (Ei,j / Emax_j ascending)
            core_order = sorted( range(self.num_cores), key=lambda j: (energies[j]/self.emax[j]) )
            for j in core_order:
                util_required = utils[j]
                energy_required = util_required * energies[j]
                if (current_util[j] + util_required <= 1.0) and (current_energy[j] + energy_required <= self.emax[j]):
                    best_core = j
                    break
            if best_core is not None:
                j = best_core
                am[task_idx][j] = util_required
                current_util[j] += util_required
                current_energy[j] += energy_required
            else:
                remaining_tasks.append(task_idx)
        return am, current_util, current_energy, remaining_tasks

    def allocate_migrate(self, remaining_tasks, am, current_util, current_energy, ts_start, ts_end):
        ts_length = ts_end - ts_start
        for task_idx in remaining_tasks:
            Ti, Ci, utils, energies = self.tasks[task_idx]
            required = 1.0  # Sum of (allocated_util / utils[j]) must be >=1.0
            # Order cores by energy efficiency for this task
            core_order = sorted( range(self.num_cores), key=lambda j: (energies[j]/self.emax[j]) )
            for j in core_order:
                if required <= 0:
                    break
                Ui_j = utils[j]
                Ei_j = energies[j]
                available_util = 1.0 - current_util[j]
                available_energy = (self.emax[j] - current_energy[j]) / Ei_j if Ei_j != 0 else float('inf')
                max_util = min(available_util, available_energy)
                # Maximum allocation to contribute to required: required * Ui_j
                possible_alloc = min(max_util, required * Ui_j)
                if possible_alloc > 0:
                    am[task_idx][j] += possible_alloc
                    current_util[j] += possible_alloc
                    current_energy[j] += possible_alloc * Ei_j
                    required -= possible_alloc / Ui_j
            if required > 1e-6:
                raise ValueError(f"Task {task_idx} cannot be allocated")
        return am

    def generate_schedule_for_ts(self, ts_start, ts_end, am):
        ts_length = ts_end - ts_start
        schedule = {j: [] for j in range(self.num_cores)}
        for j in range(self.num_cores):
            time_used = 0.0
            current_time = ts_start
            # Sort tasks allocated to this core by allocated share descending
            tasks_on_core = [(i, am[i][j]) for i in range(self.num_tasks) if am[i][j] > 0]
            tasks_on_core.sort(key=lambda x: -x[1])
            for i, alloc in tasks_on_core:
                duration = alloc * ts_length
                start = current_time
                end = start + duration
                if end > ts_end:
                    end = ts_end
                schedule[j].append( (start, end, i) )
                current_time = end
                if current_time >= ts_end:
                    break
        return schedule

    def generate_schedule(self):
        for ts_start, ts_end in self.time_slices:
            # Calculate rewards for this time slice
            sorted_tasks = self.calculate_rewards(ts_start)
            # Allocate non-migrating tasks
            am, current_util, current_energy, remaining = self.allocate_non_migrate(sorted_tasks, ts_start, ts_end)
            # Allocate migrating tasks
            if remaining:
                am = self.allocate_migrate(remaining, am, current_util, current_energy, ts_start, ts_end)
            # Generate schedule for this time slice
            ts_schedule = self.generate_schedule_for_ts(ts_start, ts_end, am)
            # Merge into global schedule
            for j in ts_schedule:
                self.schedule[j].extend(ts_schedule[j])
        # Sort each core's schedule by start time
        for j in self.schedule:
            self.schedule[j].sort(key=lambda x: x[0])
        return self.schedule

def main():
    emax, tasks = read_input_csv('implement.csv')
    scheduler = QATEScheduler(emax, tasks)
    schedule = scheduler.generate_schedule()
    for core in schedule:
        print(f"Core {core + 1} Schedule:")
        for entry in schedule[core]:
            start, end, task = entry
            print(f"  Task τ{task + 1}: [{start:.2f}, {end:.2f})")

if __name__ == "__main__":
    main()