"""
Simple demo script to quickly test the Catan ML model
"""

from catan_board import CatanBoard
from data_generator import CatanDataGenerator
from catan_model import CatanMLModel
from catan_predictor import CatanOpeningPredictor


def quick_demo():
    """Run a quick demonstration of the Catan ML model"""
    
    print("="*70)
    print("CATAN OPENING SELECTION - QUICK DEMO")
    print("="*70)
    
    # Step 1: Generate training data
    print("\n[1/4] Generating training data...")
    generator = CatanDataGenerator(num_samples=2000)
    X, y = generator.generate_training_data()
    print(f"✓ Generated {len(X)} training samples")
    
    # Step 2: Train model
    print("\n[2/4] Training Random Forest model...")
    model = CatanMLModel(model_type='random_forest')
    model.train(X, y, validation_split=0.2, epochs=100)
    print("✓ Model trained successfully")
    
    # Step 3: Generate a board
    print("\n[3/4] Generating random Catan board...")
    board = CatanBoard(seed=123)
    print(f"✓ Board generated with {len(board.hexes)} hexes")
    
    # Show board composition
    print("\nBoard composition:")
    resource_counts = {}
    for hex_tile in board.hexes:
        resource_counts[hex_tile.resource] = resource_counts.get(hex_tile.resource, 0) + 1
    for resource, count in sorted(resource_counts.items()):
        print(f"  {resource.capitalize()}: {count}")
    
    # Step 4: Find best openings
    print("\n[4/4] Finding best opening positions...")
    predictor = CatanOpeningPredictor(model)
    best_openings = predictor.find_best_opening(board, top_k=3)
    
    print("\n" + "="*70)
    print("TOP 3 RECOMMENDED OPENING POSITIONS")
    print("="*70)
    
    for i, (settlement1, settlement2, score) in enumerate(best_openings, 1):
        print(f"\n🏆 Rank #{i} - Score: {score:.2f}/100")
        
        # Get detailed metrics
        metrics = predictor.explain_position(board, settlement1, settlement2)
        s1 = metrics['settlement1']
        s2 = metrics['settlement2']
        combined = metrics['combined']
        
        print(f"\nSettlement 1: {settlement1}")
        print(f"  Production: {s1['expected_production']:.4f}")
        print(f"  Pip count: {s1['pip_count']}")
        resources1 = [f"{r}({v:.2f})" for r, v in s1['resources'].items() if v > 0]
        if resources1:
            print(f"  Resources: {', '.join(resources1)}")
        
        print(f"\nSettlement 2: {settlement2}")
        print(f"  Production: {s2['expected_production']:.4f}")
        print(f"  Pip count: {s2['pip_count']}")
        resources2 = [f"{r}({v:.2f})" for r, v in s2['resources'].items() if v > 0]
        if resources2:
            print(f"  Resources: {', '.join(resources2)}")
        
        print(f"\nCombined:")
        print(f"  Total production: {combined['total_production']:.4f}")
        print(f"  Total pips: {combined['total_pip_count']}")
        print(f"  Resource diversity: {combined['resource_diversity']}/5")
        
        # Quick assessment
        if score > 60:
            assessment = "Excellent opening! 🌟"
        elif score > 45:
            assessment = "Strong opening ✓"
        elif score > 30:
            assessment = "Decent opening"
        else:
            assessment = "Weak opening - look for alternatives"
        print(f"\n  Assessment: {assessment}")
    
    print("\n" + "="*70)
    print("DEMO COMPLETE!")
    print("="*70)
    print("\nTo explore more options, try:")
    print("  - python3 main.py --mode train --samples 10000")
    print("  - python3 main.py --mode predict --board-seed 42")
    print("  - python3 main.py --mode compare")
    print()


if __name__ == '__main__':
    quick_demo()

