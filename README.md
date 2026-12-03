# DL- Developing a Recurrent Neural Network Model for Stock Prediction
## Name: Mukesh R
## Reg No: 212224240098

## AIM
To develop a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data.

## Problem Statement and Dataset


## DESIGN STEPS
### STEP 1: 
Load and normalize data, create sequences.

### STEP 2:
Convert data to tensors and set up DataLoader.

### STEP 3:
Define the RNN model architecture.

### STEP 4:
Summarize, compile with loss and optimizer.

### STEP 5:
Train the model with loss tracking.

### STEP 6:
Predict on test data, plot actual vs. predicted prices.

## PROGRAM

```
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import torch
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# --- End of re-defining dependencies --- 
# Re-define train_model locally to return train_losses
def train_model(model, train_loader, criterion, optimizer, epochs=20):
    train_losses = []
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_losses.append(total_loss / len(train_loader))
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss / len(train_loader):.4f}")
    return train_losses

# Call the (redefined) train_model function to get the losses
train_losses = train_model(model, train_loader, criterion, optimizer, epochs=20)

# Plot training loss
print('Name:RENICK FABIAN RAJESH')
print('Register Number:212224230227')
plt.plot(train_losses, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training Loss Over Epochs')
plt.legend()
plt.show()

## Step 4: Make Predictions on Test Set
model.eval()
with torch.no_grad():
    predicted = model(x_test_tensor.to(device)).cpu().numpy()
    actual = y_test_tensor.cpu().numpy()

# Inverse transform the predictions and actual values
predicted_prices = scaler.inverse_transform(predicted)
actual_prices = scaler.inverse_transform(actual)

# Plot the predictions vs actual prices
print('Name:RAMANUJAM G')
print('Register Number:212224240129')
plt.figure(figsize=(10, 6))
plt.plot(actual_prices, label='Actual Price')
plt.plot(predicted_prices, label='Predicted Price')
plt.xlabel('Time')
plt.ylabel('Price')
plt.title('Stock Price Prediction using RNN')
plt.legend()
plt.show()
print(f'Predicted Price: {predicted_prices[-1]}')
print(f'Actual Price: {actual_prices[-1]}')

```

### OUTPUT

## Training Loss Over Epochs Plot
<img width="358" height="511" alt="image" src="https://github.com/user-attachments/assets/5cdce0c0-f984-40de-a1d1-890bec8108f8" />

## True Stock Price, Predicted Stock Price vs time
<img width="797" height="648" alt="Screenshot 2026-09-02 160017" src="https://github.com/user-attachments/assets/30758e0f-8181-4784-a3a2-375527fd4fdb" />


### Predictions
<img width="1116" height="860" alt="Screenshot 2026-09-02 155819" src="https://github.com/user-attachments/assets/38bf4b20-7788-47fc-a7be-055ed497894d" />



## RESULT
Thus, a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data has been developed successfully.

