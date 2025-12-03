from leaf_gene import FullLeafGene
from typing import Tuple, Optional
import numpy as np


def intersect_ray_line_with_leaf_plane(
    point: Tuple[float, float, float], other_gene: FullLeafGene, solar_angle: float
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Intersect the ray from point towards the sun with the leaf plane.

    The sun is at solar_angle from the z-axis, moving in a plane parallel to x-z axis.
    Solar direction: (sin(solar_angle), 0, cos(solar_angle))

    Returns the intersection point (x, y, z) or (None, None, None) if no intersection.
    """
    # Get sun direction (solar_angle is angle from z-axis)
    sun_dir = np.array([np.sin(solar_angle), 0, np.cos(solar_angle)])

    # Get leaf parameters
    height = other_gene.get_height()
    azimuth, inclination = other_gene.get_orientation()
    length, width = other_gene.get_leaf_size()

    if length == 0 or width == 0:
        return (None, None, None)

    # Compute leaf plane normal from azimuth and inclination
    # Leaf normal in spherical coordinates
    normal = np.array(
        [
            np.sin(inclination) * np.cos(azimuth),
            np.sin(inclination) * np.sin(azimuth),
            np.cos(inclination),
        ]
    )

    # Leaf center point (ellipse center after rotation)
    # The ellipse is shifted by length/2 in local y, then rotated
    cos_az, sin_az = np.cos(azimuth), np.sin(azimuth)
    cos_inc, sin_inc = np.cos(inclination), np.sin(inclination)

    # Local center is at (0, length/2, 0)
    local_center = np.array([0, length / 2, 0])

    # Rotate by azimuth first
    x1 = local_center[0] * cos_az - local_center[1] * sin_az
    y1 = local_center[0] * sin_az + local_center[1] * cos_az
    z1 = local_center[2]

    # Then rotate by inclination
    center = np.array(
        [x1, y1 * cos_inc - z1 * sin_inc, y1 * sin_inc + z1 * cos_inc + height]
    )

    # Ray-plane intersection
    # Ray: P = point + t * sun_dir
    # Plane: (P - center) · normal = 0
    # Solve for t: (point + t * sun_dir - center) · normal = 0
    # t = (center - point) · normal / (sun_dir · normal)

    denom = np.dot(sun_dir, normal)

    # If denominator is close to 0, ray is parallel to plane
    if abs(denom) < 1e-10:
        return (None, None, None)

    point_arr = np.array(point)
    t = np.dot(center - point_arr, normal) / denom

    # Compute intersection point
    intersection = point_arr + t * sun_dir

    return (float(intersection[0]), float(intersection[1]), float(intersection[2]))


def leaf_plane_interesection_point_is_towards_sun(
    start_point: Tuple[float, float, float],
    end_point: Tuple[float, float, float],
    solar_angle: float,
) -> bool:
    """
    Check if the end_point (intersection) is towards the sun from start_point.

    The sun direction is (sin(solar_angle), 0, cos(solar_angle)).
    We check if the vector from start to end has a positive dot product with sun direction.
    """
    if end_point[0] is None or end_point[1] is None or end_point[2] is None:
        return False

    # Sun direction
    sun_dir = np.array([np.sin(solar_angle), 0, np.cos(solar_angle)])

    # Vector from start to end
    direction = np.array(
        [
            end_point[0] - start_point[0],
            end_point[1] - start_point[1],
            end_point[2] - start_point[2],
        ]
    )

    # Check if the direction aligns with sun direction (positive dot product)
    # and the distance is positive (t > 0)
    dot_product = np.dot(direction, sun_dir)

    return dot_product > 0


def leaf_plane_intersection_point_is_inside_leaf(
    point: Tuple[float, float, float], other_gene: FullLeafGene
) -> bool:
    """
    Check if the point is inside the elliptical leaf.

    Transform the point to the local coordinate system of the leaf,
    then check if it satisfies the ellipse equation.
    """
    if point[0] is None or point[1] is None or point[2] is None:
        return False

    # Get leaf parameters
    height = other_gene.get_height()
    azimuth, inclination = other_gene.get_orientation()
    length, width = other_gene.get_leaf_size()

    if length == 0 or width == 0:
        return False

    # Convert point to numpy array
    p = np.array(point)

    # Compute leaf center (same as in intersect_ray_line_with_leaf_plane)
    cos_az, sin_az = np.cos(azimuth), np.sin(azimuth)
    cos_inc, sin_inc = np.cos(inclination), np.sin(inclination)

    local_center = np.array([0, length / 2, 0])

    # Rotate by azimuth first
    x1 = local_center[0] * cos_az - local_center[1] * sin_az
    y1 = local_center[0] * sin_az + local_center[1] * cos_az
    z1 = local_center[2]

    # Then rotate by inclination
    center = np.array(
        [x1, y1 * cos_inc - z1 * sin_inc, y1 * sin_inc + z1 * cos_inc + height]
    )

    # Transform point to local coordinates (inverse rotation)
    # First translate to center
    p_centered = p - center

    # Inverse rotation by inclination (rotate by -inclination)
    p1 = np.array(
        [
            p_centered[0],
            p_centered[1] * cos_inc + p_centered[2] * sin_inc,
            -p_centered[1] * sin_inc + p_centered[2] * cos_inc,
        ]
    )

    # Inverse rotation by azimuth (rotate by -azimuth)
    local_p = np.array(
        [p1[0] * cos_az + p1[1] * sin_az, -p1[0] * sin_az + p1[1] * cos_az, p1[2]]
    )

    # In local coordinates, ellipse center is at (0, length/2, 0)
    # Ellipse equation: (x / (width/2))^2 + ((y - length/2) / (length/2))^2 <= 1
    # Since we already centered at (0, length/2, 0), we check:
    # (local_p[0] / (width/2))^2 + (local_p[1] / (length/2))^2 <= 1

    # Check if point is approximately on the plane (z should be ~0 in local coords)
    if abs(local_p[2]) > 0.1:  # Tolerance for numerical errors
        return False

    # Check ellipse equation
    ellipse_value = (local_p[0] / (width / 2)) ** 2 + (local_p[1] / (length / 2)) ** 2

    return ellipse_value <= 1.0


def is_occluded(
    point: Tuple[float, float, float], other_gene: FullLeafGene, solar_angle: float
) -> bool:
    """
    Check if the point is occluded by the other leaf
    """
    leaf_plane_intersection_point = intersect_ray_line_with_leaf_plane(
        point, other_gene, solar_angle
    )
    if leaf_plane_intersection_point is None:
        return False

    if leaf_plane_interesection_point_is_towards_sun(
        point, leaf_plane_intersection_point, solar_angle
    ) and leaf_plane_intersection_point_is_inside_leaf(
        leaf_plane_intersection_point, other_gene
    ):
        return True
    return False
