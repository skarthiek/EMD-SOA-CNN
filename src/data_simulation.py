import os
import numpy as np
import pandas as pd

def simulate_ev_data(num_samples=10000, seed=42):
    np.random.seed(seed)
    
    # Time steps
    timestamps = pd.date_range(start="2026-07-01 00:00:00", periods=num_samples, freq="10s")
    
    # 1. Driving Signals
    # Speed (km/h) modeled as a random walk with boundaries
    speed = np.zeros(num_samples)
    speed[0] = 30.0
    for i in range(1, num_samples):
        # random fluctuation + tendency to return to average speed of 50 km/h
        change = np.random.normal(0, 5) - 0.05 * (speed[i-1] - 50.0)
        speed[i] = np.clip(speed[i-1] + change, 0.0, 120.0)
        
    # Acceleration (m/s^2) derived from speed change, but scaled to match paper's 2.1 to 22.4 range
    # Note: 2.1 to 22.4 m/s^2 is extremely high acceleration for normal EVs (except sports mode/accel spikes),
    # but we will scale it to fit the paper's specified ranges.
    raw_accel = np.diff(speed) / 10.0 # change in m/s approximately
    raw_accel = np.insert(raw_accel, 0, 0.0)
    # Scale raw_accel to range [2.1, 22.4] for non-zero movements, otherwise small idle noise
    acceleration = np.zeros(num_samples)
    mask = np.abs(raw_accel) > 0.1
    acceleration[mask] = 2.1 + (np.abs(raw_accel[mask]) / (np.max(np.abs(raw_accel)) + 1e-5)) * (22.4 - 2.1)
    # add some noise
    acceleration[~mask] = np.random.uniform(0, 0.5, size=np.sum(~mask))
    
    # 2. Vehicle Parameters
    # Wheel efficiency ranges from 104 to 273 Wh/km
    wheel_efficiency = np.random.uniform(104, 273, size=num_samples)
    
    # State of Health (SOH) degradation over time (slow decay)
    battery_soh = np.linspace(98.5, 95.2, num_samples) + np.random.normal(0, 0.05, num_samples)
    battery_soh = np.clip(battery_soh, 0.0, 100.0)
    
    # Battery temperature (C)
    battery_temp = 25.0 + 0.1 * speed + np.random.normal(0, 1.0, num_samples)
    
    # 3. Environmental factors
    # Road grade (%) modeled with low frequency sine waves + noise
    road_grade = 5.0 * np.sin(np.linspace(0, 20 * np.pi, num_samples)) + np.random.normal(0, 0.5, num_samples)
    road_grade = np.clip(road_grade, -15.0, 15.0)
    
    # Traffic Level / Congestion (0 to 1)
    traffic_level = 0.5 + 0.3 * np.sin(np.linspace(0, 4 * np.pi, num_samples)) + np.random.uniform(-0.2, 0.2, num_samples)
    traffic_level = np.clip(traffic_level, 0.0, 1.0)
    
    # 4. Cognitive Radio Signals (CRN)
    # Frequency bands (1 to 6 GHz)
    frequency_band = np.random.uniform(1.0, 6.0, size=num_samples)
    # Available bandwidth (MHz)
    available_bandwidth = np.random.uniform(10.0, 100.0, size=num_samples)
    # Packet arrival rate (packets/sec)
    packet_arrival_rate = 50.0 + 20.0 * traffic_level + np.random.normal(0, 5.0, num_samples)
    # Interference ratio / Noise ratio
    interference_ratio = np.random.uniform(0.1, 0.9, size=num_samples)
    
    # 5. Target: Energy Consumption (kW)
    # Energy consumption modeled based on physics: mass, aerodynamic drag, rolling resistance, road grade power
    # Standard EV power: P = speed * (a * accel + b * grade + c * speed^2) + baseline
    # Let's scale it to fit the paper's scenarios (peaks 245-350 kW for High, 160-295 kW for Current Day, etc.)
    # We will simulate a baseline "Current Day" demand and scale it.
    base_power = (speed / 3.6) * (1.5 * acceleration + 9.8 * (road_grade / 100.0)) + 0.001 * (speed ** 2.5)
    # Scale and shift to match the paper's Current Day range (e.g., average daily requirement 120-225 kW)
    energy_consumption = 120.0 + (base_power - np.min(base_power)) / (np.max(base_power) - np.min(base_power) + 1e-5) * (225.0 - 120.0)
    # Add random noise to make it realistic
    energy_consumption += np.random.normal(0, 8.0, num_samples)
    # Ensure it's non-negative
    energy_consumption = np.clip(energy_consumption, 10.0, 500.0)
    
    # Create DataFrame
    df = pd.DataFrame({
        "timestamp": timestamps,
        "speed": speed,
        "acceleration": acceleration,
        "wheel_efficiency": wheel_efficiency,
        "battery_soh": battery_soh,
        "battery_temp": battery_temp,
        "road_grade": road_grade,
        "traffic_level": traffic_level,
        "frequency_band": frequency_band,
        "available_bandwidth": available_bandwidth,
        "packet_arrival_rate": packet_arrival_rate,
        "interference_ratio": interference_ratio,
        "energy_consumption": energy_consumption
    })
    
    return df

if __name__ == "__main__":
    print("Simulating EV energy consumption data...")
    df = simulate_ev_data(num_samples=10000)
    
    # Create data directory if it doesn't exist
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/ev_simulated_data.csv", index=False)
    print(f"Data simulated successfully. Saved to 'data/ev_simulated_data.csv'. Shape: {df.shape}")
