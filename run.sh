#!/bin/bash
set -e

echo "=========================================================="
echo "Starting EV Energy Demand Prediction & Conservation Project"
echo "=========================================================="

# 1. Initialize Virtual Environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment 'venv'..."
    /opt/homebrew/bin/python3 -m venv venv
fi

echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# 2. Install dependencies
echo "Installing dependencies from requirements.txt..."
pip install -r requirements.txt

# 3. Create necessary folders
mkdir -p data plots src

# 4. Run data simulation
echo "Running EV and CRN data simulation..."
python src/data_simulation.py

# 5. Run model training and optimization
echo "Running EMD-CNN-SOA and baseline model training..."
python src/train.py

# 6. Generate figures and plots
echo "Generating visual plots and comparative metrics..."
python src/visualize.py

echo "=========================================================="
echo "Pipeline Execution Completed Successfully!"
echo "Find predictions and metrics under 'data/'"
echo "Find generated figures and plots under 'plots/'"
echo "=========================================================="
