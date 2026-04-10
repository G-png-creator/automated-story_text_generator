import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import re

# Load dataset safely
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "../dataset/story.txt")

with open(file_path, "r", encoding="utf-8") as f:
    text = f.read().lower().split()

# Vocabulary
vocab = sorted(set(text))

word_to_ix = {w: i for i, w in enumerate(vocab)}
ix_to_word = {i: w for i, w in enumerate(vocab)}

# Model
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(len(vocab), 50)
        self.lstm = nn.LSTM(50, 100, batch_first=True)
        self.fc = nn.Linear(100, len(vocab))

    def forward(self, x):
        x = self.embed(x)
        x, _ = self.lstm(x)
        x = self.fc(x[:, -1])
        return x

# Initialize model
model = Model()

# Load trained model safely
model_path = os.path.join(BASE_DIR, "story_model.pth")
model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
model.eval()

# Temperature sampling
def sample(pred, temperature=0.8):
    pred = F.softmax(pred, dim=1).detach().numpy().ravel()

    pred = np.log(pred + 1e-8) / temperature
    exp_pred = np.exp(pred)
    pred = exp_pred / np.sum(exp_pred)

    return np.random.choice(len(pred), p=pred)

# ✅ Generate function (FIXED + CLEAN)
def generate(seed, num_words=60, temperature=0.7):

    words = seed.lower().split()

    for _ in range(num_words):

        seq = words[-4:]
        seq = [word_to_ix.get(w, 0) for w in seq]

        seq = torch.tensor([seq])

        with torch.no_grad():
            pred = model(seq)

        index = sample(pred, temperature)
        next_word = ix_to_word[index]

        # Avoid repetition
        if len(words) > 2 and next_word == words[-1]:
            continue

        words.append(next_word)

    # 🔥 POST-PROCESSING (NOW INSIDE FUNCTION)
    story = " ".join(words)

    story = re.sub(r'\s+', ' ', story)

    sentences = story.split('.')

    clean_sentences = []
    seen = set()

    for s in sentences:
        s = s.strip().capitalize()

        if len(s.split()) < 4:
            continue
        if s in seen:
            continue

        seen.add(s)
        clean_sentences.append(s)

    clean_sentences = clean_sentences[:8]

    story = ". ".join(clean_sentences) + "."

    return story


# Test
if __name__ == "__main__":
    print(generate("once upon a time"))