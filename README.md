# GPT — Sıfırdan Mimari ve Kodlama Rehberi

**Generatively Pretrained Transformer (GPT)** mimarisini boş bir Python dosyasından başlayarak, PyTorch koduyla ve
interaktif görsellerle adım adım anlatan Türkçe bir web rehberi.

🔗 **Canlı site:** [https://birdalugur.github.io/gpt-tutorial/](https://birdalugur.github.io/gpt-tutorial/)

Rehber boyunca Tiny Shakespeare veri seti (1.115.394 karakter, 65 benzersiz karakter) üzerinde karakter tabanlı,
decoder-only bir transformer language model kurulur. Validation loss, eğitilmemiş bigram modelindeki **4.87**
değerinden ölçeklenmiş ~10.8M parameter'lık GPT'de **1.48**'e iner.

## Bölümler

| # | Bölüm | İçerik |
|---|---|---|
| 01 | Giriş | Probabilistic language modeling, "Attention Is All You Need" (2017), GPT, Tiny Shakespeare |
| 02 | Veri Keşfi, Tokenization ve Train/Val Split | Character-level `encode`/`decode`, SentencePiece, tiktoken ve BPE, vocabulary size ile sequence length trade-off'u, %90/%10 ayrım |
| 03 | Data Loader, Context Length ve Batching | `block_size`, `block_size + 1` penceresinden eğitim örnekleri, `(B, T)` tensor'ları, `torch.manual_seed(1337)` |
| 04 | Bigram Language Model | `nn.Embedding`, `(B, T, C)` logits, `F.cross_entropy` ve reshape, −ln(1/65) ≈ 4.17, `generate`, AdamW, `estimate_loss`, device yönetimi |
| 05 | Self-Attention'ın Matematiği | Versiyon 1 (for döngüsü), matris çarpımı hilesi, Versiyon 2 (`wei @ x`), Versiyon 3 (softmax), positional encoding, Versiyon 4 (query, key, value) |
| 06 | Attention Hakkında 6 Not | Directed graph, set üzerinde çalışma, batch bağımsızlığı, encoder ile decoder block, self-attention ile cross-attention, scaled attention |
| 07 | Transformer'ı Tamamlamak | `Head`, `MultiHeadAttention`, `FeedForward`, residual connection, LayerNorm (pre-norm), dropout, ölçekleme ve validation loss karşılaştırması |
| 08 | Decoder-Only, Üretim Ölçeği ve RLHF | Encoder-decoder mimarisi, batched multi-head attention, GELU, weight decay grupları, weight initialization, O(T²) karmaşıklık, KV-cache, pretraining, SFT, reward model ve PPO |
| 09 | Alıştırmalar | EX1–EX4 ve çözüm ipuçları |
| 10 | Sonuç ve Tam Kod | `bigram.py` ve `gpt.py` dosyalarının tamamı |

## İnteraktif modüller

1. **Character-Level Tokenizer ve BPE Karşılaştırıcı**: Yazdığınız metnin karakter listesini, `encode` çıktısını,
   `decode` doğrulamasını ve gerçek GPT-2 BPE tokenizer'ı ile token sayısı farkını canlı gösterir.
2. **`block_size` ve `(B, T)` Batch Görselleştirici**: `block_size + 1` penceresinden çıkan tüm
   `(context → target)` çiftlerini ve `get_batch` çıktısını görselleştirir.
3. **Causal Masking ve Self-Attention Laboratuvarı**: Versiyon 1–4 arasında geçiş, `Query · Key` skorları,
   `-inf` causal mask, softmax ağırlıkları ve `1 / sqrt(head_size)` ölçeklemesinin varyans ve softmax keskinliğine etkisi.
4. **Transformer Block ve Tensor Shape Gezgini**: Her katmanın giriş/çıkış tensor boyutları, parameter sayısı ve
   PyTorch kodu. Oyuncak ve ölçeklenmiş konfigürasyonlar arasında geçiş yapılabilir.
5. **Validation Loss İlerleme Grafiği ve Hyperparameter Tablosu**: 8 aşamanın kayıp düşüşü ve `bigram` → `gpt` →
   `GPT-3` hyperparameter karşılaştırması.

Bunlara ek olarak `generate` döngüsü, matris çarpımı hilesi, BatchNorm ile LayerNorm karşılaştırması, dropout ve log
ölçekli büyüklük karşılaştırması için küçük laboratuvarlar bulunur.

## Kod

- [`code/bigram.py`](code/bigram.py): baseline bigram language model (~120 satır).
- [`code/gpt.py`](code/gpt.py): ölçeklenmiş decoder-only GPT (~200 satır, ~10.8M parameter).

Çalıştırmak için PyTorch kurulu olmalı ve veri seti indirilmelidir:

```bash
wget https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt -O input.txt
python code/bigram.py
python code/gpt.py   # güçlü bir GPU önerilir
```

## Yerelde çalıştırma

Node.js 20 veya üzeri gereklidir.

```bash
npm install
npm run dev        # geliştirme sunucusu: http://localhost:5173/gpt-tutorial/
npm run build      # üretim derlemesi: dist/
npm run preview    # derlenmiş siteyi önizle: http://localhost:4173/gpt-tutorial/
```

## Teknik yapı

- [Vite](https://vite.dev/) ile derlenen, framework kullanmayan statik bir site.
- Matematik ifadeleri [KaTeX](https://katex.org/), kod blokları [highlight.js](https://highlightjs.org/) ile
  **derleme anında** HTML'e dönüştürülür. Tarayıcıda ham LaTeX görünmez.
- Diyagramlar elle yazılmış SVG'lerdir ve açık/koyu temaya uyum sağlar.
- GPT-2 BPE tokenizer'ı ([gpt-tokenizer](https://github.com/niieani/gpt-tokenizer)) yalnızca ilgili modül
  açıldığında ayrı bir parça olarak yüklenir.
- Site `/gpt-tutorial/` base path'i ile derlenir. `.github/workflows/deploy-pages.yml`, `main` dalına her push'ta
  siteyi GitHub Pages'e yayınlar.

```
├── code/                 # bigram.py ve gpt.py
├── public/               # favicon
├── src/
│   ├── index.html        # sayfa iskeleti
│   ├── main.js           # tema, içindekiler, kopyalama, widget başlatma
│   ├── styles.css
│   ├── sections/         # bölüm içerikleri ve SVG diyagramları
│   └── widgets/          # interaktif modüller
└── vite.config.js        # include, KaTeX ve highlight.js derleme eklentisi
```
