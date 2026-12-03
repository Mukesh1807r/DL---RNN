# DL- Developing a Recurrent Neural Network Model for Stock Prediction

## AIM
To develop a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data.

## Problem Statement and Dataset



## DESIGN STEPS
## STEP 1:
Load and normalize data, create sequences.

## STEP 2:
Convert data to tensors and set up DataLoader.

## STEP 3:
Define the RNN model architecture.

## STEP 4:
Summarize, compile with loss and optimizer.

## STEP 5:
Train the model with loss tracking.

## STEP 6:
Predict on test data, plot actual vs. predicted prices.





## PROGRAM

### Name: Mukesh R

### Register Number: 212224240098

```

import numpy as np
import pandas as pd

## Step 3: Train the Model


def train_model(model, train_loader, criterion, optimizer, epochs=20):
    train_losses = []
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch =x_batch.to(device),y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_losses.append(total_loss / len(train_loader))
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss / len(train_loader):.4f}")
# Plot training loss
   
    plt.plot(train_losses, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training Loss Over Epochs')
    plt.legend()
    plt.show()
train_model(model,train_loader,criterion,optimizer)

## Step 4: Make Predictions on Test Set
model.eval()
with torch.no_grad():
    predicted = model(x_test_tensor.to(device)).cpu().numpy()
    actual = y_test_tensor.cpu().numpy()

# Inverse transform the predictions and actual values
predicted_prices = scaler.inverse_transform(predicted)
actual_prices = scaler.inverse_transform(actual)

# Plot the predictions vs actual prices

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

<img width="462" height="715" alt="image" src="https://github.com/user-attachments/assets/f3e17f8f-a2d2-4f25-8f05-9b822eb19360" />

<img width="780" height="595" alt="image" src="https://github.com/user-attachments/assets/4193ddc2-a954-4809-9b78-905be5b8c9f8" />

## True Stock Price, Predicted Stock Price vs time

### Predictions

<img width="1097" height="792" alt="image" src="https://github.com/user-attachments/assets/547f19c5-6d1c-430b-a621-336116481a78" />


## RESULT
Thus, a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data has been developed successfully

import pandas as pd
import matplotlib.pyplot as plt
