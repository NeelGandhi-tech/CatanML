"""
Catan Opening Predictor
Uses the trained model to find the best opening settlements for a given board.
"""

import numpy as np
from typing import List, Tuple, Dict
from catan_board import CatanBoard
from data_generator import CatanDataGenerator


class CatanOpeningPredictor:
    """Predicts the best opening settlements for a Catan board"""
    
    def __init__(self, model):
        """
        Initialize predictor with a trained model.
        
        Args:
            model: Trained CatanMLModel instance
        """
        self.model = model
        self.data_generator = CatanDataGenerator()
    
    def find_best_opening(self, board: CatanBoard, top_k=5) -> List[Tuple]:
        """
        Find the best opening settlement positions for a given board.
        
        Args:
            board: CatanBoard instance
            top_k: Number of top positions to return
        
        Returns:
            List of tuples: (settlement1, settlement2, predicted_score)
        """
        vertices = board.get_all_valid_vertices()
        
        # Generate all valid settlement pairs
        candidates = []
        features = []
        
        print(f"Evaluating possible opening positions...")
        
        # Sample vertices for efficiency (can evaluate all for smaller boards)
        import random
        sampled_vertices = vertices if len(vertices) < 100 else random.sample(vertices, 100)
        
        for i, v1 in enumerate(sampled_vertices):
            for j, v2 in enumerate(sampled_vertices):
                if i >= j:  # Avoid duplicates and self-pairs
                    continue
                
                # Check if positions are valid (not too close)
                if not board.are_vertices_adjacent(v1, v2):
                    # Extract features
                    feature_vector = self.data_generator._extract_features(board, v1, v2)
                    features.append(feature_vector)
                    candidates.append((v1, v2))
        
        if not candidates:
            print("No valid opening positions found!")
            return []
        
        print(f"Found {len(candidates)} valid opening combinations")
        
        # Predict scores
        features_array = np.array(features)
        predictions = self.model.predict(features_array)
        
        # Get top k
        top_indices = np.argsort(predictions)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            v1, v2 = candidates[idx]
            score = predictions[idx]
            results.append((v1, v2, score))
        
        return results
    
    def explain_position(self, board: CatanBoard, 
                        settlement1: Tuple[int, int, int],
                        settlement2: Tuple[int, int, int]) -> Dict:
        """
        Explain why a position is good or bad with detailed metrics.
        
        Args:
            board: CatanBoard instance
            settlement1: First settlement vertex
            settlement2: Second settlement vertex
        
        Returns:
            Dictionary with detailed metrics
        """
        metrics = {}
        
        # Settlement 1 metrics
        metrics['settlement1'] = {
            'position': settlement1,
            'expected_production': board.get_vertex_value(settlement1),
            'pip_count': board.get_vertex_pip_count(settlement1),
            'resources': board.get_vertex_resources(settlement1),
            'adjacent_hexes': len(board.vertices.get(settlement1, []))
        }
        
        # Settlement 2 metrics
        metrics['settlement2'] = {
            'position': settlement2,
            'expected_production': board.get_vertex_value(settlement2),
            'pip_count': board.get_vertex_pip_count(settlement2),
            'resources': board.get_vertex_resources(settlement2),
            'adjacent_hexes': len(board.vertices.get(settlement2, []))
        }
        
        # Combined metrics
        resources1 = board.get_vertex_resources(settlement1)
        resources2 = board.get_vertex_resources(settlement2)
        all_resources = {}
        for r, v in resources1.items():
            all_resources[r] = all_resources.get(r, 0) + v
        for r, v in resources2.items():
            all_resources[r] = all_resources.get(r, 0) + v
        
        metrics['combined'] = {
            'total_production': board.get_vertex_value(settlement1) + 
                              board.get_vertex_value(settlement2),
            'total_pip_count': board.get_vertex_pip_count(settlement1) + 
                             board.get_vertex_pip_count(settlement2),
            'resource_diversity': sum(1 for v in all_resources.values() if v > 0.01),
            'total_resources': all_resources
        }
        
        # Model prediction
        feature_vector = self.data_generator._extract_features(board, settlement1, settlement2)
        predicted_score = self.model.predict(feature_vector.reshape(1, -1))[0]
        metrics['predicted_score'] = predicted_score
        
        return metrics
    
    def print_position_analysis(self, board: CatanBoard,
                               settlement1: Tuple[int, int, int],
                               settlement2: Tuple[int, int, int]):
        """Print a human-readable analysis of a position"""
        metrics = self.explain_position(board, settlement1, settlement2)
        
        print("\n" + "="*60)
        print("OPENING POSITION ANALYSIS")
        print("="*60)
        
        print(f"\nPredicted Score: {metrics['predicted_score']:.2f}/100")
        
        print("\n--- Settlement 1 ---")
        s1 = metrics['settlement1']
        print(f"Position: {s1['position']}")
        print(f"Expected Production: {s1['expected_production']:.4f}")
        print(f"Pip Count: {s1['pip_count']}")
        print(f"Adjacent Hexes: {s1['adjacent_hexes']}")
        print("Resources:")
        for resource, value in s1['resources'].items():
            if value > 0:
                print(f"  {resource}: {value:.4f}")
        
        print("\n--- Settlement 2 ---")
        s2 = metrics['settlement2']
        print(f"Position: {s2['position']}")
        print(f"Expected Production: {s2['expected_production']:.4f}")
        print(f"Pip Count: {s2['pip_count']}")
        print(f"Adjacent Hexes: {s2['adjacent_hexes']}")
        print("Resources:")
        for resource, value in s2['resources'].items():
            if value > 0:
                print(f"  {resource}: {value:.4f}")
        
        print("\n--- Combined Analysis ---")
        combined = metrics['combined']
        print(f"Total Production: {combined['total_production']:.4f}")
        print(f"Total Pip Count: {combined['total_pip_count']}")
        print(f"Resource Diversity: {combined['resource_diversity']}/5")
        print("Total Resource Production:")
        for resource, value in combined['total_resources'].items():
            print(f"  {resource}: {value:.4f}")
        
        # Provide recommendations
        print("\n--- Recommendations ---")
        if combined['total_production'] > 0.5:
            print("✓ Excellent expected production!")
        elif combined['total_production'] > 0.35:
            print("✓ Good expected production")
        else:
            print("⚠ Low expected production - consider other positions")
        
        if combined['resource_diversity'] == 5:
            print("✓ Perfect resource diversity - all 5 resources!")
        elif combined['resource_diversity'] >= 4:
            print("✓ Good resource diversity")
        else:
            print("⚠ Limited resource diversity - may need to trade frequently")
        
        if combined['total_pip_count'] >= 14:
            print("✓ Excellent pip count - high probability numbers!")
        elif combined['total_pip_count'] >= 10:
            print("✓ Good pip count")
        else:
            print("⚠ Low pip count - risky numbers")
        
        print("="*60 + "\n")
    
    def visualize_board_scores(self, board: CatanBoard):
        """Create a simple visualization of vertex scores"""
        print("\n" + "="*60)
        print("BOARD HEATMAP (Vertex Values)")
        print("="*60)
        
        vertices = board.get_all_valid_vertices()
        values = [board.get_vertex_value(v) for v in vertices]
        
        if not values:
            print("No vertices found!")
            return
        
        min_val = min(values)
        max_val = max(values)
        
        print(f"\nVertex Value Range: {min_val:.4f} to {max_val:.4f}")
        print(f"Average Value: {np.mean(values):.4f}")
        print(f"Number of Vertices: {len(vertices)}")
        
        # Sort and show top vertices
        vertex_scores = [(v, board.get_vertex_value(v)) for v in vertices]
        vertex_scores.sort(key=lambda x: x[1], reverse=True)
        
        print("\nTop 10 Individual Vertex Positions:")
        for i, (vertex, score) in enumerate(vertex_scores[:10], 1):
            resources = board.get_vertex_resources(vertex)
            resource_str = ", ".join([f"{r}:{v:.2f}" for r, v in resources.items() if v > 0])
            print(f"{i}. Position {vertex}: {score:.4f} [{resource_str}]")
        
        print("="*60 + "\n")

