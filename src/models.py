import torch
import torch.nn as nn

class EVCNNModel(nn.Module):
    def __init__(self, num_channels=5, window_size=16):
        """
        CNN Model as specified in the paper:
        - Conv2D (32 filters, 3x3)
        - MaxPool2D (2x2)
        - Conv2D (64 filters, 3x3)
        - MaxPool2D (2x2)
        - Flatten
        - FC (128)
        - Dropout (0.5)
        - FC (1) -> Linear Output
        """
        super(EVCNNModel, self).__init__()
        
        # We pad the height/width to ensure we don't reduce dimensions too quickly
        # Input shape: (Batch, 1, num_channels, window_size)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=(3, 3), padding=(1, 1))
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 2))
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3, 3), padding=(1, 1))
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 2))
        
        # Calculate flatten size dynamically
        temp_input = torch.zeros(1, 1, num_channels, window_size)
        x = self.pool1(torch.relu(self.conv1(temp_input)))
        x = self.pool2(torch.relu(self.conv2(x)))
        self.flat_size = x.numel()
        
        self.fc1 = nn.Linear(self.flat_size, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 1)
        
    def forward(self, x):
        # x shape: (Batch, num_channels, window_size)
        # Reshape to (Batch, 1, num_channels, window_size) to treat channels as 2D height/width
        x = x.unsqueeze(1)
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class EVLSTMModel(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=64, num_layers=2):
        super(EVLSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        # x shape: (Batch, window_size, input_dim)
        out, (h, c) = self.lstm(x)
        # Take the output of the last time step
        out = self.fc(out[:, -1, :])
        return out

class EVRNNModel(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=64, num_layers=2):
        super(EVRNNModel, self).__init__()
        self.rnn = nn.RNN(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        out, h = self.rnn(x)
        out = self.fc(out[:, -1, :])
        return out

class EVDeepCNNModel(nn.Module):
    def __init__(self, input_dim=8, window_size=16):
        """
        Deep CNN model trained on raw inputs (no EMD).
        """
        super(EVDeepCNNModel, self).__init__()
        self.conv1 = nn.Conv1d(input_dim, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2)
        
        # Calculate flatten size
        temp_input = torch.zeros(1, input_dim, window_size)
        x = self.pool(torch.relu(self.conv1(temp_input)))
        x = self.pool(torch.relu(self.conv2(x)))
        self.flat_size = x.numel()
        
        self.fc1 = nn.Linear(self.flat_size, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 1)
        
    def forward(self, x):
        # x shape: (Batch, window_size, input_dim)
        # Conv1d expects (Batch, input_dim, window_size)
        x = x.transpose(1, 2)
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

if __name__ == "__main__":
    # Quick shapes test
    print("Testing neural network architectures...")
    x_emd = torch.randn(32, 5, 16)
    x_raw = torch.randn(32, 16, 8)
    
    cnn = EVCNNModel(num_channels=5, window_size=16)
    lstm = EVLSTMModel(input_dim=8)
    rnn = EVRNNModel(input_dim=8)
    deep_cnn = EVDeepCNNModel(input_dim=8, window_size=16)
    
    print("EMD-CNN output shape:", cnn(x_emd).shape)
    print("LSTM output shape:", lstm(x_raw).shape)
    print("RNN output shape:", rnn(x_raw).shape)
    print("Deep-CNN output shape:", deep_cnn(x_raw).shape)
