import numpy as np

class SearchHistory:
    """Счётчик вычислений и история лучшего найденного решения."""

    def __init__(self, f):
        self.f = f
        self.nfe = 0
        self.best_f = np.inf
        self.best_x = None
        self.history = []
        self.coordinate = None
        self.fixed_point = None

    def evaluate(self, x):
        """Вычисляет функцию и обновляет лучшее решение."""
        x = np.array(x, dtype=float)
        candidate = float(self.f(x))
        self.nfe += 1
        if candidate < self.best_f:
            self.best_f, self.best_x = (candidate, x.copy())
        self.history.append(self.best_f)
        return candidate

    def full_point(self, coordinates):
        """Вставляет изменяемую координату в двумерную точку."""
        if self.coordinate is None:
            return np.array(coordinates, dtype=float)
        point = self.fixed_point.copy()
        point[self.coordinate] = coordinates[0]
        return point

    def evaluate_subproblem(self, coordinates):
        """Вычисляет полную функцию для текущей подзадачи."""
        return self.evaluate(self.full_point(coordinates))

def save_snapshot(snapshots, search, stage, points):
    """Сохраняет популяцию и лучшее решение для графиков."""
    snapshots.append(dict(nfe=search.nfe, stage=stage, pop=np.array(points, float), best=search.best_x.copy()))

def improve_source(source_index, population, values, failed_attempts, evaluate, lower_bounds, upper_bounds,
    random_generator):
    """Создаёт соседний источник и принимает его, если он лучше."""
    population_size, dimension = population.shape
    other_index = int(random_generator.integers(population_size - 1))
    other_index = other_index if other_index < source_index else other_index + 1
    coordinate_index = int(random_generator.integers(dimension))

    candidate = population[source_index].copy()
    candidate[coordinate_index] = np.clip(population[source_index, coordinate_index] + random_generator.uniform(-1,
        1) * (population[source_index, coordinate_index] - population[other_index, coordinate_index]),
        lower_bounds[coordinate_index], upper_bounds[coordinate_index])
    candidate_value = evaluate(candidate)

    if candidate_value < values[source_index]:
        population[source_index], values[source_index], failed_attempts[source_index] = (candidate, candidate_value, 0)
    else:
        failed_attempts[source_index] += 1

def bee_search(evaluate, search, evaluation_limit, lower_bounds, upper_bounds, random_generator, full_point, snapshots,
    stage, population_size, limit, patience, tol):
    """Пчелиный поиск: рабочие пчёлы, наблюдатели и разведчик."""
    dimension = lower_bounds.size
    limit = population_size * dimension if limit is None else limit
    population = random_generator.uniform(lower_bounds, upper_bounds, (population_size, dimension))
    values = np.full(population_size, np.inf)
    failed_attempts = np.zeros(population_size, dtype=int)

    for source_index in range(population_size):
        if search.nfe >= evaluation_limit:
            if source_index:
                save_snapshot(snapshots, search, stage, [full_point(x) for x in population[:source_index]])
            return
        values[source_index] = evaluate(population[source_index])
    save_snapshot(snapshots, search, stage, [full_point(x) for x in population])

    stalled_cycles, previous_best = (0, search.best_f)
    while search.nfe < evaluation_limit:
        for source_index in range(population_size):
            if search.nfe >= evaluation_limit:
                break
            improve_source(source_index, population, values, failed_attempts, evaluate, lower_bounds, upper_bounds,
                random_generator)

        fitness = 1.0 + np.abs(values)
        nonnegative = values >= 0
        fitness[nonnegative] = 1.0 / (1.0 + values[nonnegative])
        probabilities = fitness / fitness.sum()

        for _ in range(population_size):
            if search.nfe >= evaluation_limit:
                break
            improve_source(int(random_generator.choice(population_size, p=probabilities)), population, values,
                failed_attempts, evaluate, lower_bounds, upper_bounds, random_generator)

        source_index = int(np.argmax(failed_attempts))
        if failed_attempts[source_index] > limit and search.nfe < evaluation_limit:
            population[source_index] = random_generator.uniform(lower_bounds, upper_bounds)
            values[source_index] = evaluate(population[source_index])
            failed_attempts[source_index] = 0

        save_snapshot(snapshots, search, stage, [full_point(x) for x in population])
        stalled_cycles = 0 if previous_best - search.best_f > tol else stalled_cycles + 1
        previous_best = search.best_f
        if stalled_cycles >= patience:
            break

def sample_and_golden_search(evaluate, search, evaluation_limit, lower_bounds, upper_bounds, random_generator,
    full_point, snapshots, stage, sample_size):
    """Выбирает лучший случайный образец и уточняет его золотым сечением."""
    sample_points = np.sort(random_generator.uniform(lower_bounds[0], upper_bounds[0], sample_size))
    sample_values = []
    for t in sample_points:
        if search.nfe >= evaluation_limit:
            if sample_values:
                save_snapshot(snapshots, search, stage,
                    [full_point(np.array([candidate])) for candidate in sample_points[:len(sample_values)]])
            return
        sample_values.append(evaluate(np.array([t])))
    save_snapshot(snapshots, search, stage, [full_point(np.array([t])) for t in sample_points])

    best_sample_index = int(np.argmin(sample_values))
    left_bound = sample_points[max(best_sample_index - 1, 0)]
    right_bound = sample_points[min(best_sample_index + 1, sample_size - 1)]

    golden_ratio = (np.sqrt(5.0) - 1.0) / 2.0
    left_point = right_bound - golden_ratio * (right_bound - left_bound)
    right_point = left_bound + golden_ratio * (right_bound - left_bound)

    if search.nfe >= evaluation_limit:
        return
    left_value = evaluate(np.array([left_point]))
    if search.nfe >= evaluation_limit:
        return
    right_value = evaluate(np.array([right_point]))

    while search.nfe < evaluation_limit and right_bound - left_bound > 1e-10:
        if left_value < right_value:
            right_bound = right_point
            right_point = left_point
            right_value = left_value
            left_point = right_bound - golden_ratio * (right_bound - left_bound)
            left_value = evaluate(np.array([left_point]))
        else:
            left_bound = left_point
            left_point = right_point
            left_value = right_value
            right_point = left_bound + golden_ratio * (right_bound - left_bound)
            right_value = evaluate(np.array([right_point]))

    save_snapshot(snapshots, search, stage, [full_point(np.array([t])) for t in (left_bound, right_bound)])

def make_result(search, switches, snapshots):
    """Собирает результат в словарь требуемого формата."""
    return dict(x=search.best_x, f=search.best_f, nfe=search.nfe, history=search.history, switches=switches,
        snapshots=snapshots)

def get_bounds(bounds):
    """Разделяет интервалы на нижние и верхние границы."""
    bounds = np.asarray(bounds, dtype=float)
    return (bounds[:, 0], bounds[:, 1])

def coordinate_search(f, bounds, max_nfe, seed, solver, split, solver_params):
    """Последовательно решает две координатные подзадачи с общим бюджетом."""
    random_generator = np.random.default_rng(seed)
    search = SearchHistory(f)
    lower_bounds, upper_bounds = get_bounds(bounds)
    snapshots, switches = ([], [])

    initial_second_coordinate = random_generator.uniform(lower_bounds[1], upper_bounds[1])
    search.coordinate = 0
    search.fixed_point = np.array([0.0, initial_second_coordinate])
    solver(search.evaluate_subproblem, search, max(1, int(max_nfe * split)), lower_bounds[:1], upper_bounds[:1],
        random_generator, search.full_point, snapshots, 1, **solver_params)
    if search.nfe >= max_nfe:
        return make_result(search, switches, snapshots)

    switches.append(search.nfe)
    search.coordinate = 1
    search.fixed_point = search.best_x.copy()
    solver(search.evaluate_subproblem, search, max_nfe, lower_bounds[1:], upper_bounds[1:], random_generator,
        search.full_point, snapshots, 2, **solver_params)
    return make_result(search, switches, snapshots)

def optimize(f, bounds, max_nfe=10000, seed=None, constraints=None, sn=10, limit=None, patience=30, tol=1e-10,
    split=0.5, **params):
    """Гибрид: покоординатная декомпозиция с ABC внутри каждой подзадачи."""
    solver_params = dict(population_size=sn, limit=limit, patience=patience, tol=tol)
    return coordinate_search(f, bounds, max_nfe, seed, bee_search, split, solver_params)

def optimize_decomp(f, bounds, max_nfe=10000, seed=None, m=15, split=0.5):
    """Декомпозиция со случайной выборкой и золотым сечением, без ABC."""
    return coordinate_search(f, bounds, max_nfe, seed, sample_and_golden_search, split, dict(sample_size=m))

def optimize_abc(f, bounds, max_nfe=10000, seed=None, sn=30, limit=None, patience=30, tol=1e-10):
    """Обычный ABC на всей двумерной области, без декомпозиции."""
    random_generator = np.random.default_rng(seed)
    search = SearchHistory(f)
    lower_bounds, upper_bounds = get_bounds(bounds)
    snapshots = []
    search.coordinate = None

    bee_search(search.evaluate_subproblem, search, max_nfe, lower_bounds, upper_bounds, random_generator,
        search.full_point, snapshots, 1, sn, limit, patience, tol)
    return make_result(search, [], snapshots)
