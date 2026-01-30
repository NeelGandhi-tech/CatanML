# Catan Opening Selection ML Model

A machine learning model that predicts the best opening settlement positions in the board game Catan (Settlers of Catan).

## Overview

This project uses machine learning to analyze Catan board configurations and recommend optimal starting positions. The model considers multiple factors:

- **Expected Resource Production**: Probability-weighted resource generation
- **Pip Count**: Traditional Catan metric (dots under numbers)
- **Resource Diversity**: Having access to all 5 resource types
- **Resource Balance**: Avoiding over-reliance on one resource
- **Number Quality**: Favoring high-probability numbers (6, 8, 5, 9)

## Features

- **Multiple ML Models**: Random Forest, Gradient Boosting, and Neural Network options
- **Board Representation**: Full Catan board with hexes, numbers, and vertex positions
- **Smart Data Generation**: Creates training data using expert heuristics
- **Position Analysis**: Detailed explanations of why positions are strong/weak
- **Board Visualization**: Heatmaps showing best individual vertices

## Installation

```bash
# Install required packages
pip install -r requirements.txt
```

## Quick Start

### Run the Demo

```bash
python3 demo.py
```

This will train a model and show the top 3 opening positions for a random board.

### Command Line Usage

```bash
# Train a model
python3 main.py --mode train --samples 10000 --model-type random_forest

# Find best opening for a board
python3 main.py --mode predict --board-seed 42

# Compare different models
python3 main.py --mode compare
```

## Project Structure

```
├── catan_board.py          # Board representation and game logic
├── data_generator.py       # Training data generation
├── catan_model.py          # ML models (RF, GB, NN)
├── catan_predictor.py      # Prediction and analysis
├── main.py                 # Main script
├── demo.py                 # Quick demo script
├── requirements.txt        # Dependencies
└── README.md              # This file
```

## How It Works

### Data Generation

The training data is synthetically generated using expert Catan heuristics:
- Random board configurations
- Valid settlement position pairs
- Expert-based scoring (production, pips, diversity, etc.)

### Model Training

Three model types are available:
- **Random Forest**: Fast, interpretable, good baseline
- **Gradient Boosting**: Often best performance
- **Neural Network**: Deep learning approach (requires PyTorch)

### Prediction

The trained model evaluates all valid opening position pairs and ranks them by predicted score (0-100).

## Example Output

```
🏆 Rank #1 - Score: 78.45/100

Settlement 1: (1, 0, 2)
  Production: 0.2817
  Pip count: 9
  Resources: wood(0.08), wheat(0.14), ore(0.14)

Settlement 2: (-1, 1, 4)
  Production: 0.2417
  Pip count: 7
  Resources: brick(0.08), wheat(0.06), sheep(0.14)

Combined:
  Total production: 0.5234
  Total pips: 16
  Resource diversity: 5/5
```

## Model Performance

With 10,000 training samples, typical performance:
- **Random Forest**: R² ~0.95, RMSE ~4.5
- **Gradient Boosting**: R² ~0.96, RMSE ~4.2
- **Neural Network**: R² ~0.94, RMSE ~5.0

## Usage in Python

```python
from catan_board import CatanBoard
from catan_model import CatanMLModel
from catan_predictor import CatanOpeningPredictor
from data_generator import CatanDataGenerator

# Generate training data
generator = CatanDataGenerator(num_samples=5000)
X, y = generator.generate_training_data()

# Train model
model = CatanMLModel(model_type='random_forest')
model.train(X, y)

# Create a board
board = CatanBoard(seed=42)

# Find best openings
predictor = CatanOpeningPredictor(model)
best_openings = predictor.find_best_opening(board, top_k=5)
```

## Limitations

- **Synthetic Data**: Model is trained on heuristics, not real game outcomes
- **Simplified Rules**: Doesn't consider ports, robber, or later game development
- **Static Analysis**: Doesn't account for opponent positions or strategy

## Future Improvements

- [ ] Add port positions and values
- [ ] Consider opponent blocking strategies
- [ ] Train on real game data from online platforms
- [ ] Add second settlement placement (after seeing opponents)
- [ ] Interactive GUI for board setup

## License

This project is for educational purposes. Catan is a trademark of Catan GmbH.

