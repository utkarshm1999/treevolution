import pyvista as pv
from typing import List
import random
import numpy as np
import pickle
import subprocess
import sys
from leaf_gene import FullLeafGene, TREE_TRUNK_HEIGHT
from tree import Tree

POPULATION_SIZE = 80
NUMBER_OF_GENERATIONS = 400
PLOT_REFRESH_INTERVAL = 30
SELECTION_PRESSURE = 10.0


def save_tree_data(tree_leaves: List[FullLeafGene], generation: int, filename: str):
    """Save tree data to file."""
    with open(filename, "wb") as f:
        pickle.dump((tree_leaves, generation), f)


def visualize_tree_file(filename: str):
    """Load and visualize tree from file - used in separate process."""
    with open(filename, "rb") as f:
        tree_leaves, generation = pickle.load(f)

    plotter = pv.Plotter()
    plotter.set_background("white")

    # Enable depth peeling for better transparency handling (helps with occlusion)
    plotter.enable_depth_peeling(number_of_peels=4)

    # Add trunk
    trunk = pv.Cylinder(
        center=[0, 0, TREE_TRUNK_HEIGHT / 2],
        direction=[0, 0, 1],
        radius=0.01,
        height=TREE_TRUNK_HEIGHT,
    )
    plotter.add_mesh(trunk, color="brown", opacity=1.0)

    # Calculate leaf depths for back-to-front rendering
    leaf_data = []
    for LG in tree_leaves:
        P = LG.sample_leaf_surface(samples=50)
        if P is None:
            continue

        # Calculate centroid depth for sorting
        centroid = np.array([np.mean(P[0]), np.mean(P[1]), np.mean(P[2])])
        depth = np.linalg.norm(centroid)  # Distance from origin

        avg_z = np.mean(P[2])
        height_ratio = np.clip(avg_z / TREE_TRUNK_HEIGHT, 0.0, 1.0)
        green_intensity = height_ratio * 0.5 + 0.4

        leaf_data.append((depth, P, green_intensity))

    # Sort leaves by depth (furthest first for back-to-front rendering)
    leaf_data.sort(key=lambda x: x[0], reverse=True)

    # Add leaves in sorted order with full opacity for proper occlusion
    for depth, P, green_intensity in leaf_data:
        points = np.column_stack((P[0], P[1], P[2]))
        cloud = pv.PolyData(points)

        try:
            surf = cloud.delaunay_2d()
            plotter.add_mesh(
                surf,
                color=(0, green_intensity, 0),
                opacity=1.0,  # Full opacity for solid leaves
                show_edges=True,
                edge_color=(0, green_intensity * 0.7, 0),
                line_width=0.5,
                lighting=True,  # Enable lighting for better depth perception
            )
        except Exception:
            pass

    plotter.add_text(f"Generation {generation}", position="upper_edge", font_size=12)

    # Set camera for better view
    plotter.camera_position = "iso"
    plotter.camera.zoom(1.2)

    plotter.show()


def get_offspring_counts(utility_scores: List[float]) -> List[int]:
    min_score = min(utility_scores)
    shifted_scores = [score - min_score + 0.01 for score in utility_scores]
    scaled_scores = [score**SELECTION_PRESSURE for score in shifted_scores]
    total_scaled = sum(scaled_scores)

    offspring_counts_local = []
    total_assigned = 0

    for i, scaled_score in enumerate(scaled_scores):
        expected_offspring = (scaled_score / total_scaled) * POPULATION_SIZE
        count = int(expected_offspring)
        offspring_counts_local.append(count)
        total_assigned += count

    remaining = POPULATION_SIZE - total_assigned
    if remaining > 0:
        sorted_indices = sorted(
            range(len(utility_scores)),
            key=lambda idx: utility_scores[idx],
            reverse=True,
        )
        for i in range(remaining):
            offspring_counts_local[sorted_indices[i % len(sorted_indices)]] += 1

    return offspring_counts_local


def init_gen_zero() -> List[Tree]:
    gen_zero_trees = []
    for _ in range(POPULATION_SIZE):
        gen_zero_trees.append(Tree.random())
    return gen_zero_trees


if __name__ == "__main__":
    # Check if running as visualization subprocess
    if len(sys.argv) > 1 and sys.argv[1] == "--visualize":
        visualize_tree_file(sys.argv[2])
        sys.exit(0)

    # Main evolution loop
    current_generation = []
    next_generation = []

    for generation in range(NUMBER_OF_GENERATIONS):
        if generation == 0:
            current_generation = init_gen_zero()

        print(f"Generation {generation}")
        utility_scores = []
        best_tree = None
        max_utility_score = float("-inf")
        for tree in current_generation:
            score = tree.utility_score()
            utility_scores.append(score)
            if score > max_utility_score:
                max_utility_score = score
                best_tree = tree

        print(
            f"avg: {sum(utility_scores) / len(utility_scores):.4f}, "
            f"max: {max(utility_scores):.4f}, "
            f"min: {min(utility_scores):.4f}"
        )

        offspring_counts = get_offspring_counts(utility_scores)

        print(
            f"avg offspring: {sum(offspring_counts) / len(offspring_counts):.4f}, "
            f"max offspring: {max(offspring_counts)}, "
            f"min offspring: {min(offspring_counts)}"
        )

        if generation % PLOT_REFRESH_INTERVAL == 0:
            # Save tree data and launch visualization in separate process
            temp_file = f"/tmp/tree_gen_{generation}.pkl"
            save_tree_data(best_tree.viable_leaves, generation, temp_file)

            # Launch visualization in background process
            subprocess.Popen([sys.executable, __file__, "--visualize", temp_file])
            print(f"\n=== Visualization window opened for generation {generation} ===")

        for idx, tree in enumerate(current_generation):
            for _ in range(offspring_counts[idx]):
                next_generation.append(tree.clone())

        current_generation = next_generation
        next_generation = []

    print("Evolution complete!")
