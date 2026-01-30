"""
Catan Board Representation
Represents the Catan game board with hexes, vertices, and settlement positions.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict
import random


@dataclass(frozen=True)
class Hex:
    """Represents a hex tile on the Catan board"""
    resource: str  # 'wood', 'brick', 'wheat', 'sheep', 'ore', 'desert'
    number: int    # 2-12, or 0 for desert
    position: Tuple[int, int]  # (q, r) axial coordinates


class CatanBoard:
    """Represents a Catan game board"""
    
    # Resource probabilities based on dice rolls
    DICE_PROBABILITIES = {
        2: 1/36, 3: 2/36, 4: 3/36, 5: 4/36, 6: 5/36,
        7: 6/36, 8: 5/36, 9: 4/36, 10: 3/36, 11: 2/36, 12: 1/36
    }
    
    RESOURCES = ['wood', 'brick', 'wheat', 'sheep', 'ore', 'desert']
    
    def __init__(self, seed=None):
        """Initialize a random Catan board"""
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        self.hexes: List[Hex] = []
        self.vertices: Dict[Tuple[int, int, int], List[Hex]] = {}
        self._generate_standard_board()
        self._compute_vertices()
    
    def _generate_standard_board(self):
        """Generate a standard Catan board layout"""
        # Standard Catan has 19 hexes arranged in a hexagonal pattern
        # Using axial coordinates (q, r)
        hex_positions = [
            # Center ring
            (0, 0),
            # Inner ring
            (1, -1), (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1),
            # Outer ring
            (2, -2), (2, -1), (2, 0), (1, 1), (0, 2), (-1, 2),
            (-2, 2), (-2, 1), (-2, 0), (-1, -1), (0, -2), (1, -2)
        ]
        
        # Standard resource distribution
        resources = ['wood'] * 4 + ['brick'] * 3 + ['wheat'] * 4 + \
                   ['sheep'] * 4 + ['ore'] * 3 + ['desert'] * 1
        random.shuffle(resources)
        
        # Standard number distribution (excluding desert)
        numbers = [2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]
        random.shuffle(numbers)
        
        number_idx = 0
        for i, pos in enumerate(hex_positions):
            resource = resources[i]
            if resource == 'desert':
                number = 0
            else:
                number = numbers[number_idx]
                number_idx += 1
            
            self.hexes.append(Hex(resource=resource, number=number, position=pos))
    
    def _compute_vertices(self):
        """Compute all valid vertex positions and their adjacent hexes"""
        # Each hex has 6 vertices
        # Vertices are shared between hexes
        # We'll use a coordinate system where each vertex is identified by (q, r, direction)
        
        for hex_tile in self.hexes:
            q, r = hex_tile.position
            # Get 6 vertices around this hex using cube coordinates
            vertices = [
                (q, r, 0), (q, r, 1), (q, r, 2),
                (q, r, 3), (q, r, 4), (q, r, 5)
            ]
            
            for vertex in vertices:
                if vertex not in self.vertices:
                    self.vertices[vertex] = []
                self.vertices[vertex].append(hex_tile)
    
    def get_vertex_value(self, vertex: Tuple[int, int, int]) -> float:
        """
        Calculate the expected resource production value of a vertex position.
        This is the sum of (resource_value * probability) for all adjacent hexes.
        """
        if vertex not in self.vertices:
            return 0.0
        
        adjacent_hexes = self.vertices[vertex]
        total_value = 0.0
        
        # Resource values (subjective, but commonly accepted)
        resource_values = {
            'wood': 1.0,
            'brick': 1.0,
            'wheat': 1.1,
            'sheep': 1.0,
            'ore': 1.1,
            'desert': 0.0
        }
        
        for hex_tile in adjacent_hexes:
            if hex_tile.number == 0:  # Desert
                continue
            
            prob = self.DICE_PROBABILITIES.get(hex_tile.number, 0)
            value = resource_values.get(hex_tile.resource, 0)
            total_value += prob * value
        
        return total_value
    
    def get_vertex_resources(self, vertex: Tuple[int, int, int]) -> Dict[str, float]:
        """Get expected production of each resource type for a vertex"""
        if vertex not in self.vertices:
            return {}
        
        adjacent_hexes = self.vertices[vertex]
        resources = {'wood': 0, 'brick': 0, 'wheat': 0, 'sheep': 0, 'ore': 0}
        
        for hex_tile in adjacent_hexes:
            if hex_tile.number == 0:  # Desert
                continue
            
            prob = self.DICE_PROBABILITIES.get(hex_tile.number, 0)
            if hex_tile.resource in resources:
                resources[hex_tile.resource] += prob
        
        return resources
    
    def get_vertex_pip_count(self, vertex: Tuple[int, int, int]) -> int:
        """
        Get the pip count (dot count) for a vertex.
        This is a common metric in Catan where 6 and 8 have 5 pips each,
        5 and 9 have 4 pips each, etc.
        """
        if vertex not in self.vertices:
            return 0
        
        pip_values = {
            2: 1, 3: 2, 4: 3, 5: 4, 6: 5,
            8: 5, 9: 4, 10: 3, 11: 2, 12: 1
        }
        
        adjacent_hexes = self.vertices[vertex]
        total_pips = 0
        
        for hex_tile in adjacent_hexes:
            total_pips += pip_values.get(hex_tile.number, 0)
        
        return total_pips
    
    def get_all_valid_vertices(self) -> List[Tuple[int, int, int]]:
        """Get all valid vertex positions on the board"""
        return list(self.vertices.keys())
    
    def are_vertices_adjacent(self, v1: Tuple[int, int, int], v2: Tuple[int, int, int]) -> bool:
        """
        Check if two vertices are adjacent (within 2 intersections distance).
        In Catan, initial settlements must be at least 2 intersections apart.
        """
        # Simplified check: vertices sharing a hex are considered too close
        hexes1 = set(self.vertices.get(v1, []))
        hexes2 = set(self.vertices.get(v2, []))
        
        # If they share any hexes, they're too close
        if hexes1 & hexes2:
            return True
        
        # Check if they're on adjacent hexes
        for h1 in hexes1:
            for h2 in hexes2:
                q1, r1 = h1.position
                q2, r2 = h2.position
                # Adjacent if distance is 1
                distance = (abs(q1 - q2) + abs(r1 - r2) + abs(q1 + r1 - q2 - r2)) / 2
                if distance <= 1:
                    return True
        
        return False
    
    def get_board_state(self) -> np.ndarray:
        """Get a numerical representation of the board state"""
        # Create a feature vector representing the board
        state = []
        
        for hex_tile in self.hexes:
            # One-hot encode resource type
            resource_encoding = [0] * len(self.RESOURCES)
            resource_idx = self.RESOURCES.index(hex_tile.resource)
            resource_encoding[resource_idx] = 1
            state.extend(resource_encoding)
            
            # Normalize number (0-1 range)
            state.append(hex_tile.number / 12.0)
            
            # Add probability
            state.append(self.DICE_PROBABILITIES.get(hex_tile.number, 0) * 36)
        
        return np.array(state)

