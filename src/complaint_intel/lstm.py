"""The BiLSTM classifier: vocabulary, word ids, batches and the model."""
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD, UNK = 0, 1   # two reserved word ids: padding, and "a word that isn't in the vocabulary"


def build_vocab(word_lists, min_count=5):
    """Word ids from training text: every word seen at least min_count times, most common first.

    Returns itos (id -> word, a list) and stoi (word -> id, a dict). Ids 0 and 1 are <pad> and <unk>.
    Takes any iterable of word lists, so the words never all have to sit in memory at once.
    """
    counts = Counter()
    for words in word_lists:
        counts.update(words)
    kept = sorted((w for w, c in counts.items() if c >= min_count), key=lambda w: (-counts[w], w))
    itos = ["<pad>", "<unk>"] + kept
    stoi = {w: i for i, w in enumerate(itos)}
    return itos, stoi


def encode(words, stoi):
    """A complaint's words as an array of ids; words outside the vocabulary become <unk>."""
    return np.array([stoi.get(w, UNK) for w in words], dtype=np.int32)


def make_batch(ids, labels, rows, max_len):
    """The complaints at positions `rows` as three tensors: word ids, lengths and labels.

    Each complaint is cut to its first max_len words, then padded with <pad> up to the longest one in
    the batch. An empty complaint becomes a single <unk>, so the LSTM never sees a length of 0.
    """
    seqs = [ids[r][:max_len] if len(ids[r]) else np.array([UNK], dtype=np.int32) for r in rows]
    lengths = [len(s) for s in seqs]
    x = np.full((len(seqs), max(lengths)), PAD, dtype=np.int64)   # every slot starts as padding,
    for i, s in enumerate(seqs):
        x[i, :len(s)] = s                                          # then each row gets its words at the front
    return (torch.from_numpy(x),                                   # word ids, int64, as nn.Embedding expects
            torch.tensor(lengths),                                 # real words per row: int64 on the CPU, as packing needs
            torch.as_tensor(np.asarray(labels)[rows], dtype=torch.long))


def batch_rows(lengths, batch_size, shuffle, max_len, seed=None, pool=50):
    """Row positions for every batch in one pass over the data. Complaints of similar length share a batch.

    Evaluation (shuffle=False): sort everything by length. Training: shuffle all complaints, take `pool`
    batches' worth at a time, sort that pool by length, cut it into batches, then shuffle all the batches.
    The pools keep batches different from epoch to epoch while still grouping similar lengths.
    """
    lengths = np.clip(np.asarray(lengths), 1, max_len)            # the lengths make_batch will produce
    if not shuffle:
        order = np.argsort(lengths, kind="stable")
        return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(len(lengths))
    batches = []
    for start in range(0, len(shuffled), batch_size * pool):
        chunk = shuffled[start:start + batch_size * pool]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


class BiLSTM(nn.Module):
    """Word vectors -> an LSTM reading in both directions -> one summary per complaint -> 9 scores."""

    def __init__(self, vocab_size, n_classes, emb_dim=100, hidden=128, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)   # row 0 (<pad>) stays all zeros
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, n_classes)

    def forward(self, x, lengths):
        emb = self.dropout(self.embedding(x))            # dropout on the word vectors too, so no single word decides
        # Packing tells the LSTM each row's real length, so padding never reaches the summary
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)                  # h_n: each direction's memory after its last real step
        summary = torch.cat([h_n[-2], h_n[-1]], dim=1)   # forward (after the last word) + backward (after the first)
        return self.out(self.dropout(summary))           # raw scores: CrossEntropyLoss applies the softmax itself

class AttnBiLSTM(BiLSTM):
    """The BiLSTM with attention pooling: the summary is a learned weighted average of every word's output.

    Built on BiLSTM, so a given seed gives the same word table, LSTM and output layer as BiLSTM; only the
    two attention layers are new. With return_weights=True it also returns each word's weight.
    """

    def __init__(self, vocab_size, n_classes, emb_dim=100, hidden=128, dropout=0.3, att_dim=128):
        super().__init__(vocab_size, n_classes, emb_dim, hidden, dropout)
        self.att = nn.Linear(2 * hidden, att_dim)            # each word's output -> att_dim features
        self.context = nn.Linear(att_dim, 1, bias=False)     # -> one relevance score per word

    def forward(self, x, lengths, return_weights=False):
        emb = self.dropout(self.embedding(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, _ = self.lstm(packed)                       # an output at every real word, not just the last one
        outputs, _ = pad_packed_sequence(outputs, batch_first=True, total_length=x.shape[1])  # (batch, words, 256)
        relevance = self.context(torch.tanh(self.att(outputs))).squeeze(-1)                 # (batch, words)
        real = torch.arange(x.shape[1], device=x.device)[None, :] < lengths.to(x.device)[:, None]
        weights = torch.softmax(relevance.masked_fill(~real, float("-inf")), dim=1)        # padding gets exactly 0
        summary = (weights.unsqueeze(-1) * outputs).sum(dim=1)  # weighted average of the outputs: (batch, 256)
        scores = self.out(self.dropout(summary))
        return (scores, weights) if return_weights else scores

def init_embeddings(model, itos, vectors, seed=0):
    """Start the model's word table from pretrained vectors (here: skip-gram), matched word by word.

    Each word the vectors know gets its vector. Any other row (<unk>) gets random numbers on the same
    scale as the vectors, so it doesn't stand out; <pad> stays all zeros. Returns the number of rows copied.
    """
    table = np.random.default_rng(seed).normal(0, vectors.vectors.std(), size=tuple(model.embedding.weight.shape))
    table = table.astype(np.float32)
    found = [i for i, w in enumerate(itos) if w in vectors.key_to_index]
    table[found] = np.stack([vectors[itos[i]] for i in found])
    table[PAD] = 0
    with torch.no_grad():
        model.embedding.weight.copy_(torch.from_numpy(table))
    return len(found)

def predict(model, ids, labels, *, device, batch_size=256, max_len=600):
    """Product probabilities for every complaint, in the original order, and the mean loss."""
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    model.eval()                                                         # dropout off
    probs = np.zeros((len(ids), model.out.out_features), dtype=np.float32)
    total = 0.0
    with torch.no_grad():                                                # no gradients needed: faster, less memory
        for rows in batch_rows([len(i) for i in ids], batch_size, shuffle=False, max_len=max_len):
            x, lengths, y = make_batch(ids, labels, rows, max_len)
            scores = model(x.to(device), lengths)
            total += loss_fn(scores, y.to(device)).item()
            probs[rows] = torch.softmax(scores, dim=1).cpu().numpy()     # each complaint back in its own row
    return probs, total / len(ids)


def fit(model, train_ids, y_train, val_ids, y_val, *, seed, device, lr=1e-3, batch_size=64,
        max_len=600, max_epochs=12, patience=2):
    """Train until validation macro-F1 hasn't improved for `patience` epochs, then keep the best epoch's weights.

    Returns (best, history): best holds the best epoch's number, macro-F1 and weights; history has one
    dict per epoch (training loss, validation loss, validation macro-F1, seconds).
    """
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)              # made after the model, so it updates this one
    train_len = np.array([len(i) for i in train_ids])
    labels = list(range(model.out.out_features))
    best, history, bad_epochs = {"f1": -1.0}, [], 0
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()                                                    # dropout on
        total = 0.0
        for rows in batch_rows(train_len, batch_size, shuffle=True, max_len=max_len, seed=(seed, epoch)):
            x, lengths, y = make_batch(train_ids, y_train, rows, max_len)
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(device), lengths), y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += loss.item() * len(rows)
        probs, val_loss = predict(model, val_ids, y_val, device=device, max_len=max_len)
        f1 = f1_score(y_val, probs.argmax(axis=1), labels=labels, average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": total / len(train_ids), "val_loss": val_loss,
                        "val_macro_f1": float(f1), "seconds": round(time.time() - t0)})
        print(f"  epoch {epoch:2}: train loss {history[-1]['train_loss']:.3f} | val loss {val_loss:.3f} | "
              f"val macro-F1 {f1:.4f} | {history[-1]['seconds']} s", flush=True)
        if f1 > best["f1"]:
            best = {"f1": float(f1), "epoch": epoch,                     # a copy of the weights, not a live view
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best["state"])
    return best, history
