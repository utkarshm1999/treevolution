from leaf_gene import FullLeafGene
import numpy as np


def do_leaves_cross_each_other(
    leaf1: FullLeafGene, leaf2: FullLeafGene, threshold: float = 0.15
) -> bool:
    """
    Check if two leaf ellipses intersect in 3D space.

    Uses a two-stage approach:
    1. Quick rejection using bounding sphere check
    2. Detailed sampling-based proximity check

    Args:
        leaf1, leaf2: The two leaves to check
        threshold: Minimum distance to consider as intersection (default: 0.15)

    Returns:
        True if leaves intersect/cross, False otherwise

    Note: Growing from same point (bud origin) is allowed
    """
    # Get leaf properties
    h1 = leaf1.get_height()
    l1, w1 = leaf1.get_leaf_size()

    h2 = leaf2.get_height()
    l2, w2 = leaf2.get_leaf_size()

    # Handle degenerate cases (zero-size leaves)
    if (l1 == 0 or w1 == 0) or (l2 == 0 or w2 == 0):
        return False

    # Stage 1: Bounding sphere check for quick rejection
    # Center of each leaf ellipse is at height + length/2 along its normal
    # For simplicity, approximate center as (0, 0, height + length/2)
    center1 = np.array([0, 0, h1 + l1 / 2])
    center2 = np.array([0, 0, h2 + l2 / 2])

    # Radius is the maximum extent from center
    radius1 = max(l1, w1) / 2 + l1 / 2  # Add extra for offset
    radius2 = max(l2, w2) / 2 + l2 / 2

    # Check if bounding spheres intersect
    distance_between_centers = np.linalg.norm(center1 - center2)
    if distance_between_centers > (radius1 + radius2):
        # Spheres don't overlap, leaves definitely don't intersect
        return False

    # Stage 2: Sampling-based proximity check
    # Sample points on both leaf surfaces
    sample1 = leaf1.sample_leaf_surface(samples=30)
    sample2 = leaf2.sample_leaf_surface(samples=30)

    if sample1 is None or sample2 is None:
        return False

    x1, y1, z1 = sample1
    x2, y2, z2 = sample2

    # Create point arrays
    points1 = np.column_stack([x1, y1, z1])  # Shape: (30, 3)
    points2 = np.column_stack([x2, y2, z2])  # Shape: (30, 3)

    # Compute pairwise distances between all points
    # Using broadcasting: points1[:, None, :] - points2[None, :, :]
    # This creates a (30, 30, 3) array of differences
    diffs = points1[:, np.newaxis, :] - points2[np.newaxis, :, :]
    distances = np.linalg.norm(diffs, axis=2)  # Shape: (30, 30)

    # Find minimum distance
    min_distance = np.min(distances)

    # Check if minimum distance is below threshold
    return min_distance < threshold
