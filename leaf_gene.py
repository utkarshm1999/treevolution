from dataclasses import dataclass
from typing import Tuple, Optional
import random
import numpy as np

TREE_TRUNK_HEIGHT = 4
MAX_LEAF_LENGTH = 0.3
MAX_LEAF_WIDTH = 0.3
MUTATION_RATE = 0.001


@dataclass
class FullLeafGene:
    """
    The leaf gene
    """

    height: Tuple[bool, bool, bool, bool, bool, bool]
    orientation_azimuth: Tuple[bool, bool, bool, bool, bool, bool]
    orientation_inclination: Tuple[bool, bool, bool, bool, bool, bool]
    length: Tuple[bool, bool, bool, bool, bool, bool]
    width: Tuple[bool, bool, bool, bool, bool, bool]

    def get_height(self) -> float:
        pos_value = 0.0

        for index, value in enumerate[bool](self.height):
            if value:
                pos_value = pos_value + 2**index

        max_value = 2 ** len(self.height) - 1
        return (pos_value / max_value) * TREE_TRUNK_HEIGHT

    def get_orientation(self) -> Tuple[float, float]:
        azimuth_value = 0.0
        inclination_value = 0.0
        for index, value in enumerate[bool](self.orientation_azimuth):
            if value:
                azimuth_value = azimuth_value + 2**index
        for index, value in enumerate[bool](self.orientation_inclination):
            if value:
                inclination_value = inclination_value + 2**index
        max_value_azimuth = 2 ** len(self.orientation_azimuth) - 1
        max_value_inclination = 2 ** len(self.orientation_inclination) - 1
        return ((azimuth_value / max_value_azimuth) * 360), (
            (inclination_value / max_value_inclination) * 360
        )

    def get_leaf_size(self) -> Tuple[float, float]:
        length_value = 0.0
        width_value = 0.0
        for index, value in enumerate[bool](self.length):
            if value:
                length_value = length_value + 2**index
        for index, value in enumerate[bool](self.width):
            if value:
                width_value = width_value + 2**index
        max_value_length = 2 ** len(self.length) - 1
        max_value_width = 2 ** len(self.width) - 1
        return ((length_value / max_value_length) * MAX_LEAF_LENGTH), (
            (width_value / max_value_width) * MAX_LEAF_WIDTH
        )

    def sample_leaf_surface(
        self, samples: int = 30
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Sample points on the leaf surface as an ellipse oriented in 3D space.

        Args:
            samples: Number of points to sample around the ellipse perimeter

        Returns:
            Tuple of (x, y, z) numpy arrays representing points on the leaf surface,
            or None if the leaf has zero length or width
        """
        height = self.get_height()
        azimuth, inclination = self.get_orientation()
        length, width = self.get_leaf_size()

        if length == 0 or width == 0:
            return None
        # Create ellipse in x-y plane, shifted so base is at origin
        theta = np.linspace(0, 2 * np.pi, samples)
        local_x = (width / 2) * np.cos(theta)
        local_y = (length / 2) * np.sin(theta) + length / 2  # Shift by length/2
        local_z = np.zeros_like(theta)

        # Rotate points to align with normal
        # Simple approach: rotate around z by azimuth, then tilt by inclination
        cos_az, sin_az = np.cos(azimuth), np.sin(azimuth)
        cos_inc, sin_inc = np.cos(inclination), np.sin(inclination)

        # Rotate by azimuth first
        x1 = local_x * cos_az - local_y * sin_az
        y1 = local_x * sin_az + local_y * cos_az
        z1 = local_z

        # Then rotate by inclination
        x = x1
        y = y1 * cos_inc - z1 * sin_inc
        z = y1 * sin_inc + z1 * cos_inc + height
        return x, y, z

    def clone(self) -> "FullLeafGene":
        # perform mutations
        new_height = []
        for i in range(6):
            if random.random() < MUTATION_RATE:
                new_height.append(not self.height[i])
            else:
                new_height.append(self.height[i])

        new_orientation_azimuth = []
        for i in range(6):
            if random.random() < MUTATION_RATE:
                new_orientation_azimuth.append(not self.orientation_azimuth[i])
            else:
                new_orientation_azimuth.append(self.orientation_azimuth[i])

        new_orientation_inclination = []
        for i in range(6):
            if random.random() < MUTATION_RATE:
                new_orientation_inclination.append(not self.orientation_inclination[i])
            else:
                new_orientation_inclination.append(self.orientation_inclination[i])

        new_length = []
        for i in range(6):
            if random.random() < MUTATION_RATE:
                new_length.append(not self.length[i])
            else:
                new_length.append(self.length[i])

        new_width = []
        for i in range(6):
            if random.random() < MUTATION_RATE:
                new_width.append(not self.width[i])
            else:
                new_width.append(self.width[i])

        return FullLeafGene(
            height=tuple(new_height),
            orientation_azimuth=tuple(new_orientation_azimuth),
            orientation_inclination=tuple(new_orientation_inclination),
            length=tuple(new_length),
            width=tuple(new_width),
        )

    @classmethod
    def random(cls):
        """Create a random FullLeafGene"""
        return cls(
            height=tuple(random.choice([True, False]) for _ in range(6)),
            orientation_azimuth=tuple(random.choice([True, False]) for _ in range(6)),
            orientation_inclination=tuple(
                random.choice([True, False]) for _ in range(6)
            ),
            length=tuple(random.choice([True, False]) for _ in range(6)),
            width=tuple(random.choice([True, False]) for _ in range(6)),
        )
