"""
Bigram Language Model — karakter tabanlı en basit baseline.

Çalıştırmadan önce Tiny Shakespeare veri setini indirin:
    wget https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt -O input.txt
"""
import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameter'lar
batch_size = 32  # paralel işlenecek bağımsız dizi sayısı
block_size = 8  # tahmin için kullanılan maksimum context length
max_iters = 3000
eval_interval = 300
learning_rate = 1e-2
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
# ------------

torch.manual_seed(1337)

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# metinde geçen tüm benzersiz karakterler = vocabulary
chars = sorted(list(set(text)))
vocab_size = len(chars)
# karakter <-> integer eşlemeleri
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]  # encode: string -> integer listesi
decode = lambda l: ''.join([itos[i] for i in l])  # decode: integer listesi -> string

# train / validation ayrımı
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))  # ilk %90 train, kalan %10 validation
train_data = data[:n]
val_data = data[n:]


def get_batch(split):
    # girdiler x ve hedefler y'den oluşan küçük bir batch üretir
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss():
    # tek batch kaybı gürültülüdür; eval_iters batch üzerinden ortalama alınır
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        # her token, sıradaki token'ın logits değerlerini doğrudan bir lookup table'dan okur
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx ve targets: (B, T) boyutlu integer tensor'ları
        logits = self.token_embedding_table(idx)  # (B, T, C)

        if targets is None:
            loss = None
        else:
            # F.cross_entropy channel boyutunu ikinci sırada bekler: (B*T, C)
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx: mevcut bağlamın (B, T) boyutlu indeksleri
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]  # yalnızca son zaman adımı -> (B, C)
            probs = F.softmax(logits, dim=-1)  # (B, C)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx


model = BigramLanguageModel(vocab_size)
m = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    # belirli aralıklarla train ve val kaybını ölç
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch('train')

    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# modelden metin üret (0 = newline karakteri)
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
