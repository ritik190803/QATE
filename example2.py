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
    return [(deadlines[i], deadlines[i+1]) for i in range(len(deadlines)-1)]

def read_input_csv(filename):
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        data = list(reader)
    utilization_matrix = []
    periods = []
    for row in data:
        util_row = [float(x) for x in row[:-1]]
        period = int(row[-1])
        utilization_matrix.append(util_row)
        periods.append(period)
    return utilization_matrix, periods

class HeteroScheduler:
    def __init__(self, utilization_matrix, periods):
        self.utilization = utilization_matrix
        self.periods = periods
        self.num_tasks = len(utilization_matrix)
        self.num_cores = len(utilization_matrix[0]) if self.num_tasks > 0 else 0
        self.hyperperiod = compute_hyperperiod(periods)
        self.deadlines = generate_deadlines(periods, self.hyperperiod)
        self.time_slices = compute_time_slices(self.deadlines)
        self.schedule = {}  # Core -> list of (start, end, task)

    def compute_shares(self, ts_length):
        shares = []
        for i in range(self.num_tasks):
            for j in range(self.num_cores):
                u = self.utilization[i][j]
                sh = u * ts_length
                shares.append((i, j, sh))
        shares.sort(key=lambda x: x[2])
        return shares

    def allocate_non_migrate(self, sorted_shares, ts_length):
        am = [[0]*self.num_cores for _ in range(self.num_tasks)]
        core_used = [0] * self.num_cores
        migrating = []
        processed = set()

        task_entries = {}
        for (i, j, sh) in sorted_shares:
            if i not in task_entries:
                task_entries[i] = []
            task_entries[i].append((j, sh))

        L1 = sorted_shares.copy()
        L2 = []

        while L1:
            i, j, sh = L1.pop(0)
            if i in processed:
                continue
            allocated = False
            for (cj, csh) in task_entries.get(i, []):
                if core_used[cj] + csh <= ts_length:
                    am[i][cj] = csh
                    core_used[cj] += csh
                    processed.add(i)
                    allocated = True
                    L1 = [entry for entry in L1 if entry[0] != i]
                    if i in [entry[0] for entry in L2]:
                        L2 = [entry for entry in L2 if entry[0] != i]
                    break
            if not allocated:
                for (cj, csh) in task_entries.get(i, []):
                    L2.append((i, cj, csh))
                processed.add(i)
        return am, L2

    def allocate_migrate(self, L2, am, ts_length):
        if not L2:
            return am
        task = L2[0][0]
        task_entries = [entry for entry in L2 if entry[0] == task]
        L3 = task_entries.copy()
        us_i = 0
        mc = 0

        while L3:
            i, j, sh = L3.pop(0)
            core_capacity = ts_length - sum(am[x][j] for x in range(self.num_tasks))
            if core_capacity <= 0:
                continue
            if mc == 0:
                us_i = sh
            else:
                us_i = us_i * self.utilization[i][j]

            if us_i <= core_capacity:
                am[i][j] += us_i
                us_i = 0
                mc = 0
                break
            else:
                allocated = core_capacity
                am[i][j] += allocated
                us_i = (us_i - allocated) / self.utilization[i][j]
                mc += 1

        if us_i > 0:
            raise ValueError("Task set is infeasible")
        return am

    def compute_schedule_for_ts(self, ts_start, ts_end, am):
        ts_length = ts_end - ts_start
        schedule = {j: [] for j in range(self.num_cores)}
        task_migration_counts = [sum(1 for j in range(self.num_cores) if am[i][j] > 0) - 1 for i in range(self.num_tasks)]
        tasks_sorted = sorted(range(self.num_tasks), key=lambda x: -task_migration_counts[x])

        for i in tasks_sorted:
            allocations = [(j, am[i][j]) for j in range(self.num_cores) if am[i][j] > 0]
            if not allocations:
                continue
            current_time = ts_start
            for j, sh in allocations:
                if current_time >= ts_end:
                    break
                end_time = current_time + sh
                if end_time > ts_end:
                    end_time = ts_end
                schedule[j].append((current_time, end_time, i))
                current_time = end_time

        for core in schedule:
            schedule[core].sort(key=lambda x: x[0])
        return schedule

    def generate_schedule(self):
        for ts in self.time_slices:
            ts_start, ts_end = ts
            ts_length = ts_end - ts_start
            shares = self.compute_shares(ts_length)
            am, L2 = self.allocate_non_migrate(shares, ts_length)
            if L2:
                am = self.allocate_migrate(L2, am, ts_length)
            ts_schedule = self.compute_schedule_for_ts(ts_start, ts_end, am)
            for core in ts_schedule:
                if core not in self.schedule:
                    self.schedule[core] = []
                self.schedule[core].extend(ts_schedule[core])
        for core in self.schedule:
            self.schedule[core].sort(key=lambda x: x[0])
        return self.schedule

def main():
    # Example usage:
    # Assuming input.csv has the utilization matrix and periods as per the example
    utilization_matrix, periods = read_input_csv('input.csv')
    scheduler = HeteroScheduler(utilization_matrix, periods)
    schedule = scheduler.generate_schedule()
    for core in schedule:
        print(f"Core {core + 1} Schedule:")
        for entry in schedule[core]:
            start, end, task = entry
            print(f"  Task τ{task + 1}: [{start}, {end})")

if __name__ == "__main__":
    main()