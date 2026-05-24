import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

SEQ_LEN = 200
NUM_SAMPLES = 1000

X = []
Y = []

for _ in range(NUM_SAMPLES):

    signal = torch.randn(SEQ_LEN)

    # Long-range dependency
    target = torch.roll(signal, shifts=40)

    X.append(signal.unsqueeze(-1))
    Y.append(target.unsqueeze(-1))

X = torch.stack(X)
Y = torch.stack(Y)

print("Input shape:", X.shape)
print("Target shape:", Y.shape)

class SimpleSSM(nn.Module):

    def __init__(self, hidden_size=64):

        super().__init__()

        self.hidden_size = hidden_size

        self.input_proj = nn.Linear(1, hidden_size)

        self.state_matrix = nn.Parameter(
            torch.randn(hidden_size, hidden_size) * 0.1
        )

        self.output_proj = nn.Linear(hidden_size, 1)

    def forward(self, x):

        batch_size, seq_len, _ = x.shape

        h = torch.zeros(
            batch_size,
            self.hidden_size,
            device=x.device
        )

        outputs = []

        for t in range(seq_len):

            u = self.input_proj(x[:, t])

            # State Space Update
            h = torch.tanh(h @ self.state_matrix + u)

            y = self.output_proj(h)

            outputs.append(y.unsqueeze(1))

        return torch.cat(outputs, dim=1)


model = SimpleSSM().to(device)

print(model)

criterion = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

X = X.to(device)
Y = Y.to(device)

losses = []

EPOCHS = 15

for epoch in range(EPOCHS):

    model.train()

    optimizer.zero_grad()

    outputs = model(X)

    loss = criterion(outputs, Y)

    loss.backward()

    optimizer.step()

    losses.append(loss.item())

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {loss.item():.6f}")

    criterion = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

X = X.to(device)
Y = Y.to(device)

losses = []

EPOCHS = 15

for epoch in range(EPOCHS):

    model.train()

    optimizer.zero_grad()

    outputs = model(X)

    loss = criterion(outputs, Y)

    loss.backward()

    optimizer.step()

    losses.append(loss.item())

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {loss.item():.6f}")

    model.eval()

with torch.no_grad():

    sample_input = X[0:1]

    prediction = model(sample_input).cpu().squeeze().numpy()

    ground_truth = Y[0].cpu().squeeze().numpy()

plt.figure(figsize=(14,6))

plt.plot(ground_truth, label="Target Signal")

plt.plot(prediction, label="Model Prediction")

plt.title("Structured State Space Modeling")

plt.legend()

plt.grid(True)

plt.show()