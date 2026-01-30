"""
Data Generator for Catan Opening Positions
Generates training data by simulating opening selections and their outcomes.
"""

import numpy as np
from typing import List, Tuple, Dict
import random
from catan_board import CatanBoard


class CatanDataGenerator:
    """Generate training data for Catan opening position selection"""
    
    def __init__(self, num_samples=10000):
        self.num_samples = num_samples
    
    def generate_training_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate training data with features and labels.
        
        Returns:
            features: Array of shape (n_samples, n_features)
            labels: Array of shape (n_samples,) with win probability scores
        """
        features = []
        labels = []
        
        for i in range(self.num_samples):
            # Generate a random board
            board = CatanBoard(seed=i)
            
            # Get all valid vertices
            vertices = board.get_all_valid_vertices()
            
            # Randomly select two starting positions (must be 2 apart per Catan rules)
            valid_pairs = self._get_valid_settlement_pairs(board, vertices)
            
            if not valid_pairs:
                continue
            
            # Select a random pair
            settlement1, settlement2 = random.choice(valid_pairs)
            
            # Extract features for this opening
            feature_vector = self._extract_features(board, settlement1, settlement2)
            
            # Calculate a score (label) based on heuristics
            # In a real scenario, this would come from actual game outcomes
            score = self._calculate_position_score(board, settlement1, settlement2)
            
            features.append(feature_vector)
            labels.append(score)
        
        return np.array(features), np.array(labels)
    
    def _get_valid_settlement_pairs(self, board: CatanBoard, 
                                   vertices: List[Tuple[int, int, int]]) -> List[Tuple]:
        """Get all valid pairs of starting settlements"""
        valid_pairs = []
        
        # Sample a subset for efficiency
        sampled_vertices = random.sample(vertices, min(50, len(vertices)))
        
        for i, v1 in enumerate(sampled_vertices):
            for v2 in sampled_vertices[i+1:]:
                # Check if they're far enough apart
                if not board.are_vertices_adjacent(v1, v2):
                    valid_pairs.append((v1, v2))
        
        return valid_pairs
    
    def _extract_features(self, board: CatanBoard, 
                         settlement1: Tuple[int, int, int],
                         settlement2: Tuple[int, int, int]) -> np.ndarray:
        """Extract feature vector for a pair of opening settlements"""
        features = []
        
        # Features for settlement 1
        features.extend(self._extract_vertex_features(board, settlement1))
        
        # Features for settlement 2
        features.extend(self._extract_vertex_features(board, settlement2))
        
        # Combined features
        # Total expected production
        total_production = board.get_vertex_value(settlement1) + \
                          board.get_vertex_value(settlement2)
        features.append(total_production)
        
        # Total pip count
        total_pips = board.get_vertex_pip_count(settlement1) + \
                    board.get_vertex_pip_count(settlement2)
        features.append(total_pips)
        
        # Resource diversity (how many different resources)
        resources1 = board.get_vertex_resources(settlement1)
        resources2 = board.get_vertex_resources(settlement2)
        all_resources = {}
        for r, v in resources1.items():
            all_resources[r] = all_resources.get(r, 0) + v
        for r, v in resources2.items():
            all_resources[r] = all_resources.get(r, 0) + v
        
        diversity = sum(1 for v in all_resources.values() if v > 0)
        features.append(diversity)
        
        # Resource balance (standard deviation of resource production)
        resource_values = list(all_resources.values())
        if resource_values:
            balance = np.std(resource_values)
        else:
            balance = 0
        features.append(balance)
        
        return np.array(features)
    
    def _extract_vertex_features(self, board: CatanBoard,
                                 vertex: Tuple[int, int, int]) -> List[float]:
        """Extract features for a single vertex"""
        features = []
        
        # Expected production value
        features.append(board.get_vertex_value(vertex))
        
        # Pip count
        features.append(board.get_vertex_pip_count(vertex))
        
        # Resource production by type
        resources = board.get_vertex_resources(vertex)
        for resource_type in ['wood', 'brick', 'wheat', 'sheep', 'ore']:
            features.append(resources.get(resource_type, 0))
        
        # Number of adjacent hexes
        features.append(len(board.vertices.get(vertex, [])))
        
        return features
    
    def _calculate_position_score(self, board: CatanBoard,
                                  settlement1: Tuple[int, int, int],
                                  settlement2: Tuple[int, int, int]) -> float:
        """
        Calculate a score for the opening position based on expert heuristics.
        This simulates the "win probability" or "position strength".
        
        Higher scores indicate better opening positions.
        """
        score = 0.0
        
        # 1. Expected production (most important factor)
        production1 = board.get_vertex_value(settlement1)
        production2 = board.get_vertex_value(settlement2)
        total_production = production1 + production2
        score += total_production * 40  # Weight: 40
        
        # 2. Pip count (another common metric)
        pips1 = board.get_vertex_pip_count(settlement1)
        pips2 = board.get_vertex_pip_count(settlement2)
        total_pips = pips1 + pips2
        score += total_pips * 2  # Weight: 2
        
        # 3. Resource diversity (having all 5 resources is valuable)
        resources1 = board.get_vertex_resources(settlement1)
        resources2 = board.get_vertex_resources(settlement2)
        all_resources = {}
        for r, v in resources1.items():
            all_resources[r] = all_resources.get(r, 0) + v
        for r, v in resources2.items():
            all_resources[r] = all_resources.get(r, 0) + v
        
        diversity = sum(1 for v in all_resources.values() if v > 0.01)
        score += diversity * 5  # Weight: 5
        
        # 4. Bonus for having all 5 resources
        if diversity == 5:
            score += 10
        
        # 5. Wheat and ore bonus (needed for development cards and cities)
        wheat_production = all_resources.get('wheat', 0)
        ore_production = all_resources.get('ore', 0)
        score += wheat_production * 8  # Weight: 8
        score += ore_production * 8    # Weight: 8
        
        # 6. Balance penalty (too much of one resource is bad)
        resource_values = [all_resources.get(r, 0) for r in ['wood', 'brick', 'wheat', 'sheep', 'ore']]
        if resource_values:
            std_dev = np.std(resource_values)
            score -= std_dev * 3  # Penalty for imbalance
        
        # 7. Penalty for very low pip counts (avoid bad numbers like 2, 12)
        if total_pips < 6:
            score -= 10
        
        # 8. Bonus for high pip counts
        if total_pips >= 14:
            score += 5
        
        # Normalize score to 0-100 range (approximately)
        score = max(0, min(100, score))
        
        return score

