from math import cos
from typing import List
import numpy as np
from leaf_gene import FullLeafGene
from occlusion import is_occluded

ARBITRARY_SCALING_FACTOR_AREA = 1
ARBITRARY_SCALING_ANGLE_IMPORTANCE = 10
ARBITRARY_SCALING_FACTOR_REWARD = 10
ARBITRARY_OFFSET = 1


def utility_function(LeafGenes: List[FullLeafGene]) -> float:
    """
    The utility function for the tree
    """
    total_utility = 0.0
    for LG in LeafGenes:
        other_genes = [lg for lg in LeafGenes if lg != LG]
        total_utility += utility_function_for_leaf(LG, other_genes)
    return total_utility / len(LeafGenes)


def utility_function_for_leaf(
    LG: FullLeafGene, other_genes: List[FullLeafGene]
) -> float:
    length, width = LG.get_leaf_size()

    # print(
    #     f"Height: {height}, Azimuth: {azimuth}, Inclination: {inclination}, Length: {length}, Width: {width}"
    # )

    if length == 0 or width == 0:
        return 0.0

    points = LG.sample_leaf_surface(4)

    if points is None:
        return 0.0

    x_arr, y_arr, z_arr = points
    num_points = len(x_arr)

    solar_angles = np.linspace(0, np.pi, 8)
    utility = -(width * length) * ARBITRARY_SCALING_FACTOR_AREA + ARBITRARY_OFFSET

    # Get leaf orientation to compute true solar angles
    azimuth, inclination = LG.get_orientation()

    # Compute leaf normal vector
    leaf_normal = np.array(
        [
            np.sin(inclination) * np.cos(azimuth),
            np.sin(inclination) * np.sin(azimuth),
            np.cos(inclination),
        ]
    )

    # print(f"init utility: {utility}")
    for solar_angle in solar_angles:
        # Compute true solar angle (angle between sun and leaf normal)
        sun_dir = np.array([np.sin(solar_angle), 0, np.cos(solar_angle)])
        cos_true_solar_angle = np.dot(sun_dir, leaf_normal)
        relative_solar_angle = np.arccos(np.clip(cos_true_solar_angle, -1.0, 1.0))

        occluded_count = 0
        for i in range(num_points):
            point = (x_arr[i], y_arr[i], z_arr[i])
            # check if vector from point to sun hits any leaf
            for other_gene in other_genes:
                # check if vector from point to sun hits the leaf of other_gene
                # if occluded, add 1 to occluded_count
                if is_occluded(point, other_gene, solar_angle):
                    occluded_count += 1
                    break
        # print(
        #     f"adding to utility: {(occluded_count / num_points) * abs(cos(solar_angle)) * (width * length)}"
        # )
        utility += (
            (occluded_count / num_points)
            * abs(cos(relative_solar_angle))
            * (width * length)
            * (
                (1 - abs(np.pi / 2 - solar_angle) / (np.pi / 2))
                * ARBITRARY_SCALING_ANGLE_IMPORTANCE
            )
            * ARBITRARY_SCALING_FACTOR_REWARD
        )

    return utility
