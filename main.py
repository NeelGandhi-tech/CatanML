"""
Main script for Catan Opening Selection ML Model
Trains the model and provides predictions for new boards.
"""

import numpy as np
import argparse
from catan_board import CatanBoard
from data_generator import CatanDataGenerator
from catan_model import CatanMLModel
from catan_predictor import CatanOpeningPredictor


def train_model(num_samples=10000, model_type='random_forest'):
    """Train a new model"""
    print("="*70)
    print("CATAN OPENING SELECTION - MODEL TRAINING")
    print("="*70)
    
    # Generate training data
    print(f"\nGenerating {num_samples} training samples...")
    generator = CatanDataGenerator(num_samples=num_samples)
    X, y = generator.generate_training_data()
    
    print(f"Generated {len(X)} samples")
    print(f"Feature shape: {X.shape}")
    print(f"Label range: {y.min():.2f} to {y.max():.2f}")
    print(f"Label mean: {y.mean():.2f}, std: {y.std():.2f}")
    
    # Train model
    print(f"\nTraining {model_type} model...")
    model = CatanMLModel(model_type=model_type)
    model.train(X, y, validation_split=0.2, epochs=100)
    
    # Save model
    model_path = f'catan_model_{model_type}.pkl'
    model.save(model_path)
    
    # Show feature importance for tree-based models
    if model_type in ['random_forest', 'gradient_boosting']:
        print("\n" + "="*70)
        print("FEATURE IMPORTANCE")
        print("="*70)
        
        # Feature names
        feature_names = []
        for i in [1, 2]:
            feature_names.extend([
                f'settlement{i}_production',
                f'settlement{i}_pips',
                f'settlement{i}_wood',
                f'settlement{i}_brick',
                f'settlement{i}_wheat',
                f'settlement{i}_sheep',
                f'settlement{i}_ore',
                f'settlement{i}_adjacent_hexes'
            ])
        feature_names.extend([
            'total_production',
            'total_pips',
            'resource_diversity',
            'resource_balance'
        ])
        
        importances = model.get_feature_importance(feature_names)
        print("\nTop 10 Most Important Features:")
        for i, (feature, importance) in enumerate(list(importances.items())[:10], 1):
            print(f"{i}. {feature}: {importance:.4f}")
    
    return model


def predict_best_opening(board_seed=None, model_path=None, model_type='random_forest'):
    """Find the best opening for a random or specified board"""
    print("="*70)
    print("CATAN OPENING SELECTION - PREDICTION")
    print("="*70)
    
    # Load or train model
    if model_path:
        print(f"\nLoading model from {model_path}...")
        model = CatanMLModel(model_type=model_type)
        model.load(model_path)
    else:
        print("\nNo model provided, training a new one...")
        model = train_model(num_samples=5000, model_type=model_type)
    
    # Generate board
    print(f"\nGenerating Catan board (seed: {board_seed})...")
    board = CatanBoard(seed=board_seed)
    
    print("\nBoard generated!")
    print(f"Number of hexes: {len(board.hexes)}")
    print(f"Number of vertices: {len(board.vertices)}")
    
    # Show board info
    print("\nBoard Resources:")
    resource_counts = {}
    for hex_tile in board.hexes:
        resource_counts[hex_tile.resource] = resource_counts.get(hex_tile.resource, 0) + 1
    for resource, count in resource_counts.items():
        print(f"  {resource}: {count}")
    
    # Create predictor
    predictor = CatanOpeningPredictor(model)
    
    # Visualize board
    predictor.visualize_board_scores(board)
    
    # Find best openings
    print("\nFinding best opening positions...")
    best_openings = predictor.find_best_opening(board, top_k=5)
    
    print("\n" + "="*70)
    print("TOP 5 OPENING POSITIONS")
    print("="*70)
    
    for i, (settlement1, settlement2, score) in enumerate(best_openings, 1):
        print(f"\n#{i} - Score: {score:.2f}/100")
        print(f"Settlement 1: {settlement1}")
        print(f"Settlement 2: {settlement2}")
        
        # Show brief stats
        metrics = predictor.explain_position(board, settlement1, settlement2)
        combined = metrics['combined']
        print(f"Total Production: {combined['total_production']:.4f}")
        print(f"Total Pips: {combined['total_pip_count']}")
        print(f"Resource Diversity: {combined['resource_diversity']}/5")
    
    # Detailed analysis of best position
    if best_openings:
        best_settlement1, best_settlement2, best_score = best_openings[0]
        print("\n" + "="*70)
        print("DETAILED ANALYSIS OF BEST POSITION")
        predictor.print_position_analysis(board, best_settlement1, best_settlement2)
    
    return board, best_openings


def compare_models():
    """Compare different model types"""
    print("="*70)
    print("CATAN MODEL COMPARISON")
    print("="*70)
    
    # Generate data once
    print("\nGenerating training data...")
    generator = CatanDataGenerator(num_samples=5000)
    X, y = generator.generate_training_data()
    
    model_types = ['random_forest', 'gradient_boosting']
    results = {}
    
    for model_type in model_types:
        print(f"\n{'='*70}")
        print(f"Training {model_type}...")
        print('='*70)
        
        model = CatanMLModel(model_type=model_type)
        model.train(X, y, validation_split=0.2)
        results[model_type] = model
    
    print("\n" + "="*70)
    print("COMPARISON COMPLETE")
    print("="*70)
    print("\nAll models trained successfully!")
    print("You can now use any model for predictions.")
    
    return results


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Catan Opening Selection ML Model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train a model
  python main.py --mode train --samples 10000 --model-type random_forest
  
  # Predict best opening for a random board
  python main.py --mode predict --model-path catan_model_random_forest.pkl
  
  # Predict with specific board seed
  python main.py --mode predict --board-seed 42
  
  # Compare different models
  python main.py --mode compare
        """
    )
    
    parser.add_argument('--mode', type=str, default='predict',
                       choices=['train', 'predict', 'compare'],
                       help='Mode: train, predict, or compare')
    parser.add_argument('--samples', type=int, default=10000,
                       help='Number of training samples (default: 10000)')
    parser.add_argument('--model-type', type=str, default='random_forest',
                       choices=['random_forest', 'gradient_boosting', 'neural_network'],
                       help='Model type (default: random_forest)')
    parser.add_argument('--model-path', type=str, default=None,
                       help='Path to saved model (for prediction)')
    parser.add_argument('--board-seed', type=int, default=None,
                       help='Seed for board generation (default: random)')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_model(num_samples=args.samples, model_type=args.model_type)
    elif args.mode == 'predict':
        predict_best_opening(
            board_seed=args.board_seed,
            model_path=args.model_path,
            model_type=args.model_type
        )
    elif args.mode == 'compare':
        compare_models()


if __name__ == '__main__':
    main()

