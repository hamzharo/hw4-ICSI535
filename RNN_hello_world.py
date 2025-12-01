import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import os

# ============================
# Create results folder
# ============================
os.makedirs("results", exist_ok=True)

# Sample text
text = "hello world"
chars = sorted(list(set(text)))
vocab_size = len(chars)

# Mapping from characters to indices and vice versa
char_to_ix = {ch: i for i, ch in enumerate(chars)}
ix_to_char = {i: ch for i, ch in enumerate(chars)}

# Encode text as indices
data = [char_to_ix[ch] for ch in text]

# Hyperparameters
input_size = vocab_size
hidden_size = 16
output_size = vocab_size
learning_rate = 0.01
num_epochs = 200

loss_history = []

# RNN model
class SimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleRNN, self).__init__()
        self.hidden_size = hidden_size
        self.i2h = nn.Linear(input_size + hidden_size, hidden_size)
        self.i2o = nn.Linear(input_size + hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, input, hidden):
        combined = torch.cat((input, hidden), 1)
        hidden = torch.tanh(self.i2h(combined))
        output = self.softmax(self.i2o(combined))
        return output, hidden

    def init_hidden(self):
        return torch.zeros(1, self.hidden_size)

# Model, loss, optimizer
model = SimpleRNN(input_size, hidden_size, output_size)
criterion = nn.NLLLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# One-hot encoding
def one_hot(index, size):
    vec = torch.zeros(1, size)
    vec[0][index] = 1
    return vec

# ============================
# Training loop
# ============================
for epoch in range(num_epochs):
    total_loss = 0
    hidden = model.init_hidden()

    for i in range(len(data) - 1):
        input_tensor = one_hot(data[i], vocab_size)
        target_tensor = torch.tensor([data[i + 1]])

        output, hidden = model(input_tensor, hidden.detach())
        loss = criterion(output, target_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    loss_history.append(total_loss)

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch + 1}, Loss: {total_loss:.4f}")

# ============================
# Plot loss curve
# ============================
plt.figure(figsize=(6,4))
plt.plot(loss_history, label="Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("RNN Loss Curve")
plt.legend()
plt.tight_layout()
plt.savefig("results/rnn_loss.png")
plt.close()

# ============================
# Text generation
# ============================
def generate(start_char, length=20):
    model.eval()
    input_tensor = one_hot(char_to_ix[start_char], vocab_size)
    hidden = model.init_hidden()
    result = start_char

    for _ in range(length):
        output, hidden = model(input_tensor, hidden)
        _, topi = output.topk(1)
        char_index = topi[0][0].item()
        result += ix_to_char[char_index]
        input_tensor = one_hot(char_index, vocab_size)

    return result

generated_text = generate('h', 20)
print("Generated text:", generated_text)

# Save generated text to file
with open("results/rnn_generated.txt", "w") as f:
    f.write(generated_text)
