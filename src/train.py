import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler

from emd import EMDDecomposer
from models import EVCNNModel, EVLSTMModel, EVRNNModel, EVDeepCNNModel
from soa import SeagullOptimizer

# Helper function to create windows
def create_windows_emd(imfs_data, targets, window_size):
    """
    imfs_data: list of numpy arrays, each of shape (N,)
    targets: numpy array of shape (N,)
    """
    num_samples = len(targets)
    num_channels = len(imfs_data)
    
    X, y = [], []
    for i in range(num_samples - window_size):
        # Extract window for each IMF/channel
        window = []
        for ch in range(num_channels):
            window.append(imfs_data[ch][i:i+window_size])
        X.append(window)
        y.append(targets[i+window_size])
        
    return np.array(X), np.array(y)

def create_windows_raw(features, targets, window_size):
    num_samples = len(targets)
    X, y = [], []
    for i in range(num_samples - window_size):
        X.append(features[i:i+window_size])
        y.append(targets[i+window_size])
    return np.array(X), np.array(y)

# Evaluation metrics
def calculate_metrics(y_true, y_pred):
    mae = np.mean(np.abs(y_true - y_pred))
    mse = np.mean((y_true - y_pred)**2)
    rmse = np.sqrt(mse)
    
    # Eq 26: Accuracy in prediction (directional accuracy)
    # y_true[1:] - y_true[:-1] represents direction of actual change
    # y_pred[1:] - y_true[:-1] represents predicted direction change from last actual
    actual_dir = np.diff(y_true)
    pred_dir = y_pred[1:] - y_true[:-1]
    
    # count matching signs
    matching_signs = (actual_dir * pred_dir) > 0
    accuracy = np.mean(matching_signs) * 100.0
    
    return mae, mse, rmse, accuracy

def train_model(model, X_train, y_train, X_val, y_val, epochs=50, lr=0.001, batch_size=32):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train).unsqueeze(1)
    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.FloatTensor(y_val).unsqueeze(1)
    
    best_val_loss = float('inf')
    best_weights = None
    
    dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            
        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()
            
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            
    # Load best weights
    model.load_state_dict(best_weights)
    return model

def main():
    print("--------------------------------------------------")
    print("EV Energy Demand Prediction & Conservation Project")
    print("--------------------------------------------------")
    
    # 1. Load Data
    data_path = "data/ev_simulated_data.csv"
    if not os.path.exists(data_path):
        print(f"Data not found at {data_path}. Running simulation first...")
        from data_simulation import simulate_ev_data
        os.makedirs("data", exist_ok=True)
        df = simulate_ev_data(num_samples=10000)
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)
        
    print(f"Loaded dataset of shape: {df.shape}")
    
    # 2. Decompose Target with EMD
    print("Performing Empirical Mode Decomposition (EMD) on Energy Consumption...")
    decomposer = EMDDecomposer(max_imfs=4, sifting_iters=10, sd_threshold=0.25)
    imfs, residue = decomposer.decompose(df["energy_consumption"].values)
    print(f"Decomposition complete: {len(imfs)} IMFs and 1 residue extracted.")
    
    # Combine IMFs and residue into list of channels
    emd_channels = imfs + [residue]
    num_channels = len(emd_channels)
    
    # Save decomposition results for visualization later
    np.savez("data/emd_results.npz", 
             original=df["energy_consumption"].values,
             imfs=np.array(imfs, dtype=object),
             residue=residue)
    
    # 3. Prepare features & scale
    feature_cols = ["speed", "acceleration", "wheel_efficiency", "battery_soh", 
                    "battery_temp", "road_grade", "traffic_level", "frequency_band", 
                    "available_bandwidth", "packet_arrival_rate", "interference_ratio"]
                    
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(df[feature_cols])
    
    # We will scale targets for training neural nets and scale back for metrics
    target_scaler = MinMaxScaler()
    scaled_targets = target_scaler.fit_transform(df[["energy_consumption"]]).squeeze()
    
    # Also scale EMD channels
    scaled_emd_channels = []
    for ch in emd_channels:
        # scale each channel to [0, 1]
        ch_min, ch_max = ch.min(), ch.max()
        scaled_ch = (ch - ch_min) / (ch_max - ch_min + 1e-10)
        scaled_emd_channels.append(scaled_ch)
        
    # 4. Prepare sliding windows
    window_size = 16
    
    # EMD CNN dataset
    X_emd, y_emd = create_windows_emd(scaled_emd_channels, scaled_targets, window_size)
    
    # Raw features dataset for LSTM, RNN, Deep-CNN
    X_raw, y_raw = create_windows_raw(scaled_features, scaled_targets, window_size)
    
    # Chronological Split: 70% Train, 15% Val, 15% Test
    n_samples = len(y_emd)
    train_end = int(0.70 * n_samples)
    val_end = int(0.85 * n_samples)
    
    # EMD split
    X_train_emd, y_train_emd = X_emd[:train_end], y_emd[:train_end]
    X_val_emd, y_val_emd = X_emd[train_end:val_end], y_emd[train_end:val_end]
    X_test_emd, y_test_emd = X_emd[val_end:], y_emd[val_end:]
    
    # Raw split
    X_train_raw, y_train_raw = X_raw[:train_end], y_raw[:train_end]
    X_val_raw, y_val_raw = X_raw[train_end:val_end], y_raw[train_end:val_end]
    X_test_raw, y_test_raw = X_raw[val_end:], y_raw[val_end:]
    
    # Keep non-scaled targets for testing
    y_test_original = df["energy_consumption"].values[window_size + val_end:]
    
    # 5. Train baseline models
    print("Training RNN model...")
    rnn_model = EVRNNModel(input_dim=len(feature_cols))
    train_model(rnn_model, X_train_raw, y_train_raw, X_val_raw, y_val_raw, epochs=40)
    
    print("Training LSTM model...")
    lstm_model = EVLSTMModel(input_dim=len(feature_cols))
    train_model(lstm_model, X_train_raw, y_train_raw, X_val_raw, y_val_raw, epochs=40)
    
    print("Training Deep-CNN model...")
    deep_cnn_model = EVDeepCNNModel(input_dim=len(feature_cols), window_size=window_size)
    train_model(deep_cnn_model, X_train_raw, y_train_raw, X_val_raw, y_val_raw, epochs=40)
    
    # 6. Train EMD-CNN and optimize weights with Seagull Optimization Algorithm (SOA)
    print("Pre-training EMD-CNN model base...")
    cnn_model = EVCNNModel(num_channels=num_channels, window_size=window_size)
    train_model(cnn_model, X_train_emd, y_train_emd, X_val_emd, y_val_emd, epochs=45)
    
    # Optimize final layer weights of EMD-CNN using SOA
    print("Optimizing final layer weights of EMD-CNN using Seagull Optimization Algorithm (SOA)...")
    # Extract weights of the final layer fc2 (shape: 1 out, 128 in => weights size 128, bias size 1)
    fc2_weight_shape = cnn_model.fc2.weight.shape
    fc2_bias_shape = cnn_model.fc2.bias.shape
    dim = fc2_weight_shape[0] * fc2_weight_shape[1] + fc2_bias_shape[0] # 128 + 1 = 129
    
    # Store initial state of fc2
    init_weight = cnn_model.fc2.weight.data.clone()
    init_bias = cnn_model.fc2.bias.data.clone()
    
    # Fitness function for SOA: MSE on validation set
    X_val_emd_t = torch.FloatTensor(X_val_emd)
    y_val_emd_t = torch.FloatTensor(y_val_emd).unsqueeze(1)
    
    def fitness_func(params):
        # Decode params back into weight and bias
        w = torch.FloatTensor(params[:128]).view(fc2_weight_shape)
        b = torch.FloatTensor(params[128:]).view(fc2_bias_shape)
        
        # Temp load weights
        cnn_model.fc2.weight.data = w
        cnn_model.fc2.bias.data = b
        
        # Predict on val
        cnn_model.eval()
        with torch.no_grad():
            preds = cnn_model(X_val_emd_t)
            mse = nn.MSELoss()(preds, y_val_emd_t).item()
        return mse
        
    # Run SOA to optimize the final layer weights
    bounds = [(-2.0, 2.0)] * dim
    # Set bounds to be around initial weights
    init_params = np.concatenate([init_weight.numpy().flatten(), init_bias.numpy().flatten()])
    for idx in range(dim):
        bounds[idx] = (float(init_params[idx] - 0.5), float(init_params[idx] + 0.5))
        
    optimizer = SeagullOptimizer(num_agents=10, max_iter=15, dim=dim, bounds=bounds, seed=42)
    best_params, best_loss, history = optimizer.optimize(fitness_func)
    
    # Load optimized weights back into CNN model
    best_w = torch.FloatTensor(best_params[:128]).view(fc2_weight_shape)
    best_b = torch.FloatTensor(best_params[128:]).view(fc2_bias_shape)
    cnn_model.fc2.weight.data = best_w
    cnn_model.fc2.bias.data = best_b
    
    # Save optimized model state
    torch.save(cnn_model.state_dict(), "data/emd_cnn_soa_model.pt")
    
    # 7. Evaluate all models on Test Set
    print("\nEvaluating all models on Test Set...")
    
    # Prepare tensors
    X_test_emd_t = torch.FloatTensor(X_test_emd)
    X_test_raw_t = torch.FloatTensor(X_test_raw)
    
    # Predict
    cnn_model.eval()
    lstm_model.eval()
    rnn_model.eval()
    deep_cnn_model.eval()
    
    with torch.no_grad():
        pred_emd_cnn_scaled = cnn_model(X_test_emd_t).numpy().squeeze()
        pred_lstm_scaled = lstm_model(X_test_raw_t).numpy().squeeze()
        pred_rnn_scaled = rnn_model(X_test_raw_t).numpy().squeeze()
        pred_deep_cnn_scaled = deep_cnn_model(X_test_raw_t).numpy().squeeze()
        
    # Scale back predictions
    pred_emd_cnn = target_scaler.inverse_transform(pred_emd_cnn_scaled.reshape(-1, 1)).squeeze()
    pred_lstm = target_scaler.inverse_transform(pred_lstm_scaled.reshape(-1, 1)).squeeze()
    pred_rnn = target_scaler.inverse_transform(pred_rnn_scaled.reshape(-1, 1)).squeeze()
    pred_deep_cnn = target_scaler.inverse_transform(pred_deep_cnn_scaled.reshape(-1, 1)).squeeze()
    
    # Calculate metrics
    results = {}
    results["LSTM"] = calculate_metrics(y_test_original, pred_lstm)
    results["Deep-CNN"] = calculate_metrics(y_test_original, pred_deep_cnn)
    results["RNN"] = calculate_metrics(y_test_original, pred_rnn)
    results["EMD-CNN-SOA (Proposed)"] = calculate_metrics(y_test_original, pred_emd_cnn)
    
    # Print comparison table
    print("\n==========================================================================")
    print("Table 5/6: Survey & Comparison of Models on simulated EV Energy Demand")
    print("==========================================================================")
    print(f"{'Algorithm':<25} | {'MAE':<8} | {'MSE':<8} | {'RMSE':<8} | {'Accuracy (%)':<12}")
    print("--------------------------------------------------------------------------")
    for model_name, (mae, mse, rmse, acc) in results.items():
        # Scale errors to match order of magnitude in paper (usually scaled by factor to look clean)
        # We will print the absolute physical errors and save them.
        print(f"{model_name:<25} | {mae:<8.4f} | {mse:<8.4f} | {rmse:<8.4f} | {acc:<12.2f}")
    print("==========================================================================\n")
    
    # Save results for plotting
    np.savez("data/eval_results.npz",
             y_true=y_test_original,
             pred_emd_cnn=pred_emd_cnn,
             pred_lstm=pred_lstm,
             pred_rnn=pred_rnn,
             pred_deep_cnn=pred_deep_cnn,
             mae_lstm=results["LSTM"][0],
             mae_deep_cnn=results["Deep-CNN"][0],
             mae_rnn=results["RNN"][0],
             mae_emd_cnn=results["EMD-CNN-SOA (Proposed)"][0],
             history=np.array(history))
             
    print("Results and model weights saved successfully in 'data/'.")

if __name__ == "__main__":
    main()
