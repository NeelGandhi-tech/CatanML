"""
Machine Learning Model for Catan Opening Selection
Uses a neural network to predict the best opening positions.
"""

import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    PYTORCH_AVAILABLE = True
    
    class CatanNeuralNetwork(nn.Module):
        """Neural network for predicting Catan opening position scores"""
        
        def __init__(self, input_size):
            super(CatanNeuralNetwork, self).__init__()
            self.network = nn.Sequential(
                nn.Linear(input_size, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1)
            )
        
        def forward(self, x):
            return self.network(x)
    
except ImportError:
    PYTORCH_AVAILABLE = False
    print("PyTorch not available, using sklearn models only")
    CatanNeuralNetwork = None


class CatanMLModel:
    """Machine learning model for Catan opening position selection"""
    
    def __init__(self, model_type='random_forest'):
        """
        Initialize the model.
        
        Args:
            model_type: 'random_forest', 'gradient_boosting', or 'neural_network'
        """
        self.model_type = model_type
        self.scaler = StandardScaler()
        self.model = None
        self.is_trained = False
        
        if model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'gradient_boosting':
            self.model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=7,
                learning_rate=0.1,
                random_state=42
            )
        elif model_type == 'neural_network':
            if not PYTORCH_AVAILABLE:
                print("PyTorch not available, falling back to Random Forest")
                self.model_type = 'random_forest'
                self.model = RandomForestRegressor(
                    n_estimators=100,
                    max_depth=20,
                    random_state=42,
                    n_jobs=-1
                )
            else:
                # Will be initialized after we know input size
                self.model = None
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train(self, X, y, validation_split=0.2, epochs=100):
        """
        Train the model on the given data.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target values (n_samples,)
            validation_split: Fraction of data to use for validation
            epochs: Number of epochs for neural network training
        """
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        print(f"Training {self.model_type} model...")
        print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        
        if self.model_type == 'neural_network' and PYTORCH_AVAILABLE:
            self._train_neural_network(X_train_scaled, y_train, 
                                      X_val_scaled, y_val, epochs)
        else:
            # Train sklearn model
            self.model.fit(X_train_scaled, y_train)
            
            # Evaluate
            train_pred = self.model.predict(X_train_scaled)
            val_pred = self.model.predict(X_val_scaled)
            
            train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
            val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
            train_r2 = r2_score(y_train, train_pred)
            val_r2 = r2_score(y_val, val_pred)
            
            print(f"\nTraining Results:")
            print(f"Train RMSE: {train_rmse:.4f}, R²: {train_r2:.4f}")
            print(f"Val RMSE: {val_rmse:.4f}, R²: {val_r2:.4f}")
        
        self.is_trained = True
    
    def _train_neural_network(self, X_train, y_train, X_val, y_val, epochs):
        """Train PyTorch neural network"""
        # Initialize model
        input_size = X_train.shape[1]
        self.model = CatanNeuralNetwork(input_size)
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_tensor = torch.FloatTensor(y_val).reshape(-1, 1)
        
        # Training setup
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        # Training loop
        best_val_loss = float('inf')
        patience = 15
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            optimizer.zero_grad()
            outputs = self.model(X_train_tensor)
            loss = criterion(outputs, y_train_tensor)
            loss.backward()
            optimizer.step()
            
            # Validation
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val_tensor)
                val_loss = criterion(val_outputs, y_val_tensor)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, "
                      f"Train Loss: {loss.item():.4f}, "
                      f"Val Loss: {val_loss.item():.4f}")
        
        # Final evaluation
        self.model.eval()
        with torch.no_grad():
            train_pred = self.model(X_train_tensor).numpy()
            val_pred = self.model(X_val_tensor).numpy()
        
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
        train_r2 = r2_score(y_train, train_pred)
        val_r2 = r2_score(y_val, val_pred)
        
        print(f"\nFinal Results:")
        print(f"Train RMSE: {train_rmse:.4f}, R²: {train_r2:.4f}")
        print(f"Val RMSE: {val_rmse:.4f}, R²: {val_r2:.4f}")
    
    def predict(self, X):
        """
        Make predictions on new data.
        
        Args:
            X: Feature matrix (n_samples, n_features)
        
        Returns:
            Predicted scores (n_samples,)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X_scaled = self.scaler.transform(X)
        
        if self.model_type == 'neural_network' and PYTORCH_AVAILABLE:
            self.model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_scaled)
                predictions = self.model(X_tensor).numpy().flatten()
        else:
            predictions = self.model.predict(X_scaled)
        
        return predictions
    
    def save(self, filepath):
        """Save the model to disk"""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        model_data = {
            'model_type': self.model_type,
            'scaler': self.scaler,
            'is_trained': self.is_trained
        }
        
        if self.model_type == 'neural_network' and PYTORCH_AVAILABLE:
            model_data['model_state_dict'] = self.model.state_dict()
            model_data['input_size'] = list(self.model.parameters())[0].shape[1]
        else:
            model_data['model'] = self.model
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """Load a model from disk"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model_type = model_data['model_type']
        self.scaler = model_data['scaler']
        self.is_trained = model_data['is_trained']
        
        if self.model_type == 'neural_network' and PYTORCH_AVAILABLE:
            input_size = model_data['input_size']
            self.model = CatanNeuralNetwork(input_size)
            self.model.load_state_dict(model_data['model_state_dict'])
            self.model.eval()
        else:
            self.model = model_data['model']
        
        print(f"Model loaded from {filepath}")
    
    def get_feature_importance(self, feature_names=None):
        """Get feature importance scores (only for tree-based models)"""
        if self.model_type not in ['random_forest', 'gradient_boosting']:
            print("Feature importance only available for tree-based models")
            return None
        
        importances = self.model.feature_importances_
        
        if feature_names is not None:
            importance_dict = dict(zip(feature_names, importances))
            # Sort by importance
            importance_dict = dict(sorted(importance_dict.items(), 
                                        key=lambda x: x[1], reverse=True))
            return importance_dict
        
        return importances

