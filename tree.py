from dataclasses import dataclass
from typing import List
from leaf_gene import FullLeafGene
from utility_function import utility_function
from cross_over import do_leaves_cross_each_other


@dataclass
class Tree:
    """
    The tree
    """

    leaves: List[FullLeafGene]
    viable_leaves: List[FullLeafGene]

    def add_leaf(self, leaf: FullLeafGene):
        self.leaves.append(leaf)
        if self._is_leaf_viable(leaf):
            self.viable_leaves.append(leaf)

    def _is_leaf_viable(self, leaf: FullLeafGene) -> bool:
        for other_leaf in self.viable_leaves:
            if do_leaves_cross_each_other(leaf, other_leaf):
                return False
        return True

    def utility_score(self) -> float:
        return utility_function(self.viable_leaves)

    def clone(self) -> "Tree":
        child_tree = Tree(leaves=[], viable_leaves=[])
        for leaf in self.leaves:
            child_tree.add_leaf(leaf.clone())
        return child_tree

    @classmethod
    def random(cls) -> "Tree":
        tree = cls(leaves=[], viable_leaves=[])
        for _ in range(12):
            tree.add_leaf(FullLeafGene.random())
        return tree
