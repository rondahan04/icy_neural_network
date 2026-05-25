"""
train.py — Icy Tower GA+NN training script.
Requires: keras>=3.0  jax jaxlib  numpy  matplotlib

Usage:
    python train.py

Runs a genetic algorithm that evolves neural network weights to play Icy Tower.
A live matplotlib window shows fitness improving across generations.
Best weights are saved to best_weights.json after every generation.
Load those weights in the JS game's AI Mode to see the agent play.
"""

import os
if 'KERAS_BACKEND' not in os.environ:
    os.environ['KERAS_BACKEND'] = 'jax'

import matplotlib
matplotlib.use('TkAgg')           # change to 'Qt5Agg' if TkAgg is unavailable
import matplotlib.pyplot as plt
import numpy as np

from genetic_algorithm import GeneticAlgorithm
from neural_net import build_model, set_flat_weights, save_best_weights

# ── Hyperparameters ───────────────────────────────────────────────────────────
NUM_GENERATIONS  = 100
POPULATION_SIZE  = 50
ELITE_COUNT      = 10
MUTATION_STD     = 0.1
OUTPUT_PATH      = os.path.join(os.path.dirname(__file__), 'best_weights.json')


def setup_chart():
    plt.ion()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('Icy Tower — Genetic Algorithm Training', fontsize=14, fontweight='bold')

    ax_line, ax_bar = axes

    ax_line.set_title('Fitness per Generation')
    ax_line.set_xlabel('Generation')
    ax_line.set_ylabel('Best fitness (scrolled×10 + floor×50)')
    ax_line.set_xlim(1, NUM_GENERATIONS)
    ax_line.set_ylim(0, 10)
    line_best, = ax_line.plot([], [], 'b-',  linewidth=2, label='Best')
    line_avg,  = ax_line.plot([], [], 'r--', linewidth=1.5, label='Average')
    ax_line.legend(loc='upper left')

    ax_bar.set_title('Current Generation')
    ax_bar.set_ylabel('Fitness')
    bars = ax_bar.bar(['Best', 'Average'], [0, 0], color=['royalblue', 'tomato'])
    ax_bar.set_ylim(0, 10)

    plt.tight_layout()
    plt.pause(0.05)
    return fig, ax_line, ax_bar, line_best, line_avg, bars


def update_chart(fig, ax_line, ax_bar, line_best, line_avg, bars,
                 best_history, avg_history, gen):
    gens = list(range(1, len(best_history) + 1))

    line_best.set_data(gens, best_history)
    line_avg.set_data(gens, avg_history)

    cur_max = max(max(best_history), 1)
    ax_line.set_ylim(0, cur_max * 1.15)
    ax_line.set_title(f'Fitness per Generation  (gen {gen})')

    bars[0].set_height(best_history[-1])
    bars[1].set_height(avg_history[-1])
    ax_bar.set_ylim(0, cur_max * 1.15)

    fig.canvas.draw()
    plt.pause(0.01)


def main():
    ga = GeneticAlgorithm(
        pop_size=POPULATION_SIZE,
        elite_count=ELITE_COUNT,
        mutation_std=MUTATION_STD,
    )

    best_history: list[float] = []
    avg_history:  list[float] = []

    fig, ax_line, ax_bar, line_best, line_avg, bars = setup_chart()

    print('=' * 60)
    print('  Icy Tower — Genetic Algorithm Training')
    print(f'  Generations: {NUM_GENERATIONS}   Population: {POPULATION_SIZE}')
    print(f'  Elite: {ELITE_COUNT}   Mutation σ: {MUTATION_STD}')
    print(f'  Output: {OUTPUT_PATH}')
    print('=' * 60)

    for gen in range(1, NUM_GENERATIONS + 1):
        print(f'\nGeneration {gen}/{NUM_GENERATIONS}', end='  ')

        def on_agent(i, fit):
            # Progress dots while evaluating agents
            if i % 10 == 0:
                print('.', end='', flush=True)

        result = ga.next_generation(progress_callback=on_agent)
        best = result['best_fitness']
        avg  = result['avg_fitness']
        best_history.append(best)
        avg_history.append(avg)

        print(f'  best={best:.1f}  avg={avg:.1f}')

        # Save best agent's weights every generation
        export_model = build_model()
        set_flat_weights(export_model, result['best_weights'])
        save_best_weights(export_model, OUTPUT_PATH)

        update_chart(fig, ax_line, ax_bar, line_best, line_avg, bars,
                     best_history, avg_history, gen)

    print('\n' + '=' * 60)
    print(f'  Training complete.')
    print(f'  Best fitness: {max(best_history):.1f}')
    print(f'  Weights saved to: {OUTPUT_PATH}')
    print('  Open index.html → click "AI Mode" to see the agent play.')
    print('=' * 60)

    plt.ioff()
    plt.show()


if __name__ == '__main__':
    main()
