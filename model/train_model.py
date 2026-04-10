import torch
import torch.nn as nn
import torch.optim as optim

# Load dataset
text = open('dataset/story.txt').read().lower().split()

# Vocabulary
vocab = sorted(set(text))

word_to_ix = {w:i for i,w in enumerate(vocab)}
ix_to_word = {i:w for i,w in enumerate(vocab)}

seq_length = 4

data=[]

for i in range(len(text)-seq_length):

    seq = text[i:i+seq_length]

    target = text[i+seq_length]

    data.append((
        [word_to_ix[w] for w in seq],
        word_to_ix[target]
    ))

class Model(nn.Module):

    def __init__(self):

        super().__init__()

        self.embed = nn.Embedding(len(vocab),50)

        self.lstm = nn.LSTM(50,100,batch_first=True)

        self.fc = nn.Linear(100,len(vocab))

    def forward(self,x):

        x=self.embed(x)

        x,_=self.lstm(x)

        x=self.fc(x[:,-1])

        return x

model=Model()

loss_fn=nn.CrossEntropyLoss()

optimizer=optim.Adam(model.parameters())

for epoch in range(200):

    total=0

    for seq,target in data:

        seq=torch.tensor([seq])

        target=torch.tensor([target])

        optimizer.zero_grad()

        output=model(seq)

        loss=loss_fn(output,target)

        loss.backward()

        optimizer.step()

        total+=loss.item()

    if epoch%20==0:

        print(epoch,total)

torch.save(model.state_dict(),"story_model.pth")

print("Training Complete")