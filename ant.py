import random
import math
import copy
import matplotlib.pyplot as plt

cities = {
    "Москва": (55.7558, 37.6176),
    "Санкт-Петербург": (59.9343, 30.3351),
    "Новосибирск": (55.0084, 82.9357),
    "Екатеринбург": (56.8389, 60.6057),
    "Нижний Новгород": (56.2965, 43.9361),
    "Казань": (55.7887, 49.1221),
    "Самара": (53.1959, 50.1002),
    "Омск": (54.9893, 73.3682),
    "Челябинск": (55.1644, 61.4368),
    "Ростов-на-Дону": (47.2357, 39.7151),
}

city_names = list(cities.keys())
num_cities = len(city_names)


def distance(coord1, coord2):
    lat1, lon1 = coord1
    lat2, lon2 = coord2
    return math.sqrt((lat1 - lat2) ** 2 + (lon1 - lon2) ** 2) * 111


dist_matrix = [[0] * num_cities for _ in range(num_cities)]
for i in range(num_cities):
    for j in range(num_cities):
        if i != j:
            dist_matrix[i][j] = distance(cities[city_names[i]], cities[city_names[j]])

def route_length(route):
    total = 0
    for i in range(num_cities):
        from_city = route[i]
        to_city = route[(i + 1) % num_cities]
        total += dist_matrix[from_city][to_city]
    return total


class GeneticTSP:
    def __init__(self, population_size=200, mutation_rate=0.02, elite_size=2):
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.elite_size = elite_size
        self.population = []
        self.history = []  # для хранения лучших длин

    def create_individual(self):
        individual = list(range(num_cities))
        random.shuffle(individual)
        return individual

    def init_population(self):
        self.population = [self.create_individual() for _ in range(self.population_size)]

    def fitness(self, route):
        return 1.0 / route_length(route)

    def tournament_selection(self, k=3):
        best = None
        for _ in range(k):
            individual = random.choice(self.population)
            if best is None or self.fitness(individual) > self.fitness(best):
                best = individual
        return best

    def crossover(self, parent1, parent2):
        size = len(parent1)
        start, end = sorted(random.sample(range(size), 2))

        child = [-1] * size
        for i in range(start, end + 1):
            child[i] = parent1[i]

        pos = 0
        for i in range(size):
            if child[i] == -1:
                while parent2[pos] in child:
                    pos += 1
                child[i] = parent2[pos]
        return child

    def mutate(self, route):
        if random.random() < self.mutation_rate:
            i, j = random.sample(range(num_cities), 2)
            route[i], route[j] = route[j], route[i]
        return route

    def next_generation(self):
        new_population = []

        sorted_pop = sorted(self.population, key=lambda r: route_length(r))
        for i in range(self.elite_size):
            new_population.append(copy.copy(sorted_pop[i]))

        while len(new_population) < self.population_size:
            parent1 = self.tournament_selection()
            parent2 = self.tournament_selection()
            child = self.crossover(parent1, parent2)
            child = self.mutate(child)
            new_population.append(child)

        self.population = new_population

    def best_route(self):
        best = min(self.population, key=route_length)
        return best, route_length(best)

def solve_tsp_with_genetic(generations=500, verbose=True):
    ga = GeneticTSP(population_size=300, mutation_rate=0.02, elite_size=2)
    ga.init_population()

    best_length = float('inf')
    best_route = None
    no_improve_count = 0

    for gen in range(generations):
        ga.next_generation()
        current_best, current_length = ga.best_route()
        ga.history.append(current_length)

        if current_length < best_length:
            best_length = current_length
            best_route = current_best
            no_improve_count = 0
            if verbose and gen % 50 == 0:
                print(f"Поколение {gen}: лучшая длина = {best_length:.1f} км")
        else:
            no_improve_count += 1

        if no_improve_count > 150:
            if verbose:
                print(f"\nРанняя остановка на поколении {gen} (нет улучшений)")
            break

    return best_route, best_length, ga.history

def plot_route(route_indices, title="Маршрут"):
    coords = [cities[city_names[i]] for i in route_indices + [route_indices[0]]]
    x = [c[0] for c in coords]
    y = [c[1] for c in coords]

    plt.figure(figsize=(12, 8))
    plt.scatter(x, y, color='red', s=100, zorder=3)

    for i, idx in enumerate(route_indices):
        plt.annotate(city_names[idx], (x[i], y[i]), fontsize=9, ha='center', va='bottom')

    plt.plot(x, y, 'b-', alpha=0.7, linewidth=2)
    plt.title(f"{title}\nДлина: {route_length(route_indices):.1f} км")
    plt.xlabel("Широта")
    plt.ylabel("Долгота")
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_convergence(history):
    plt.figure(figsize=(12, 5))
    plt.plot(history, 'g-', linewidth=1.5)
    plt.title("Сходимость генетического алгоритма")
    plt.xlabel("Поколение")
    plt.ylabel("Лучшая длина (км)")
    plt.grid(True, alpha=0.3)
    plt.show()

def print_route(route_indices):
    route_cities = [city_names[i] for i in route_indices] + [city_names[route_indices[0]]]
    print(" -> ".join(route_cities))


def main():
    print(f"Количество городов: {num_cities}")

    best_route, best_len, history = solve_tsp_with_genetic(generations=400)

    print(f"Оптимальная длина маршрута: {best_len:.1f} км")
    print("Маршрут:")
    print_route(best_route)
    # Визуализация
    plot_route(best_route, "Лучший найденный маршрут")
    plot_convergence(history)


if __name__ == "__main__":
    main()