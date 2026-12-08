"""Local browser interface for the saved Mini-GPT checkpoint.

Run ``python gpt_gui.py`` and open http://127.0.0.1:8000 in a browser.
Requires Python 3.9+ and PyTorch. The app only generates text; it has no
training controls and never changes the saved checkpoint.
"""
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn as nn
from torch.nn import functional as F


HERE = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_PATH = os.path.join(HERE, "gpt_checkpoint.pt")
HOST = "127.0.0.1"
PORT = 8000
DEVICE = "cuda" if torch.cuda.is_available() else (
    "mps" if getattr(torch.backends, "mps", None)
    and torch.backends.mps.is_available() else "cpu"
)


PAGE = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Shakespeare Chat · Mini GPT</title>
  <style>
    :root { color-scheme:light; --ink:#28251f; --muted:#81796e; --line:#e8e1d7; --wine:#793c3c; --paper:#fffdf9; --canvas:#f4f0e9; }
    * { box-sizing:border-box }
    body { margin:0; min-height:100vh; padding:28px 16px; background:radial-gradient(ellipse at top,#fbf8f1 0%,var(--canvas) 72%); color:var(--ink); font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif }
    .app { width:min(820px,100%); height:min(850px,calc(100vh - 56px)); min-height:560px; margin:0 auto; display:flex; flex-direction:column; overflow:hidden; background:var(--paper); border:1px solid #e5ddd1; border-radius:20px; box-shadow:0 24px 80px #47331d14 }
    .topbar { display:flex; align-items:center; gap:14px; padding:16px 22px; background:#fffefa; border-bottom:1px solid var(--line) }
    .portrait { width:48px; height:48px; flex:none; object-fit:cover; object-position:center 25%; border-radius:50%; border:2px solid #e2cbb3; box-shadow:0 2px 9px #3826171c }
    h1 { margin:0; font-size:17px; line-height:1.25; letter-spacing:-.015em }
    .subtitle { margin:3px 0 0; color:var(--muted); font-size:13px }
    .presence { margin-left:auto; display:flex; align-items:center; gap:7px; color:#6c7865; font-size:12px; white-space:nowrap }
    .dot { width:8px; height:8px; border-radius:50%; background:#77906f; box-shadow:0 0 0 3px #77906f20 }
    .messages { flex:1; overflow-y:auto; padding:25px clamp(14px,5vw,42px); display:flex; flex-direction:column; gap:20px; scroll-behavior:smooth }
    .message { display:flex; align-items:flex-end; gap:10px; max-width:88% }
    .message.user { align-self:flex-end; flex-direction:row-reverse }
    .avatar { width:31px; height:31px; flex:none; object-fit:cover; object-position:center 25%; border-radius:50%; border:1px solid #e2cbb3 }
    .bubble { padding:12px 15px; border:1px solid var(--line); border-radius:16px 16px 16px 5px; background:#f6f2eb; white-space:pre-wrap; overflow-wrap:anywhere; line-height:1.7 }
    .user .bubble { color:#fffaf6; background:var(--wine); border-color:var(--wine); border-radius:16px 16px 5px 16px }
    .typing { display:inline-flex; align-items:center; gap:5px; height:20px }
    .typing i { width:6px; height:6px; display:block; border-radius:50%; background:#9e9184; animation:bounce 1s infinite ease-in-out }
    .typing i:nth-child(2) { animation-delay:.14s } .typing i:nth-child(3) { animation-delay:.28s }
    @keyframes bounce { 0%,60%,100% { transform:translateY(0); opacity:.5 } 30% { transform:translateY(-4px); opacity:1 } }
    .composer-wrap { padding:13px 18px 16px; background:#fffefa; border-top:1px solid var(--line) }
    .composer { display:flex; align-items:flex-end; gap:11px; padding:9px 10px 9px 15px; border:1px solid #ddd4c8; border-radius:16px; background:white; box-shadow:0 3px 12px #49371e0b }
    .composer:focus-within { border-color:#b8897e; box-shadow:0 0 0 3px #793c3c12 }
    textarea { flex:1; min-width:0; max-height:140px; min-height:45px; padding:10px 0; resize:vertical; border:0; outline:0; background:transparent; color:var(--ink); font:inherit; line-height:1.5 }
    textarea::placeholder { color:#a29a8e }
    button { width:42px; height:42px; flex:none; display:grid; place-items:center; border:0; border-radius:12px; background:var(--wine); color:white; cursor:pointer; transition:background .15s,transform .15s }
    button:hover { background:#633030; transform:translateY(-1px) } button:disabled { opacity:.55; cursor:wait; transform:none }
    button svg { width:19px; height:19px }
    .settings { display:flex; align-items:center; gap:14px; padding:10px 5px 0; color:var(--muted); font-size:12px }
    .settings label { display:flex; align-items:center; gap:6px }
    input { width:62px; padding:3px 5px; border:1px solid var(--line); border-radius:6px; color:var(--ink); background:white; font:inherit }
    .note { margin-left:auto; text-align:right }
    .error .bubble { color:#8b3030; background:#fff2ef; border-color:#f0d2ca }
    @media(max-width:560px) { body { padding:0 } .app { height:100dvh; min-height:480px; border:0; border-radius:0 } .topbar { padding:13px 16px } .messages { padding:20px 14px } .message { max-width:95% } .composer-wrap { padding:11px 12px 14px } .note { display:none } }
  </style>
</head>
<body>
  <main class="app" aria-label="Mini GPT chat">
    <header class="topbar">
      <img class="portrait" src="/shakespeare.png" alt="Portrait of William Shakespeare">
      <div><h1>Shakespeare Chat</h1><p class="subtitle">Mini GPT · trained on Shakespeare</p></div>
      <div class="presence"><span class="dot"></span> Local model</div>
    </header>
    <section id="messages" class="messages" aria-label="Conversation" aria-live="polite">
      <div class="message assistant"><img class="avatar" src="/shakespeare.png" alt=""><div class="bubble">Good day! Give me a line or a thought, and I shall continue it in the style of the text I have learned.</div></div>
    </section>
    <form id="chat-form" class="composer-wrap">
      <div class="composer">
        <textarea id="prompt" rows="1" placeholder="Write a prompt…" aria-label="Your message"></textarea>
        <button id="send" type="submit" aria-label="Send message" title="Send message">
          <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M5 12h13M12 5l7 7-7 7" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </button>
      </div>
      <div class="settings">
        <label for="tokens">Length <input id="tokens" type="number" min="1" max="1000" value="240" aria-label="New characters"></label>
        <label for="temperature">Creativity <input id="temperature" type="number" min="0.1" max="2" step="0.1" value="0.9" aria-label="Temperature"></label>
        <span class="note">Enter to send · Shift+Enter for a new line</span>
      </div>
    </form>
  </main>
  <script>
    const form = document.querySelector('#chat-form');
    const promptBox = document.querySelector('#prompt');
    const messages = document.querySelector('#messages');
    const send = document.querySelector('#send');
    function addMessage(role, text, extraClass = '') {
      const row = document.createElement('div');
      row.className = `message ${role} ${extraClass}`;
      if (role === 'assistant') {
        const portrait = document.createElement('img');
        portrait.className = 'avatar'; portrait.src = '/shakespeare.png'; portrait.alt = '';
        row.append(portrait);
      }
      const bubble = document.createElement('div');
      bubble.className = 'bubble'; bubble.textContent = text;
      row.append(bubble); messages.append(row); messages.scrollTop = messages.scrollHeight;
      return row;
    }
    promptBox.addEventListener('keydown', event => {
      if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); form.requestSubmit(); }
    });
    form.addEventListener('submit', async event => {
      event.preventDefault();
      const prompt = promptBox.value;
      if (!prompt.trim() || send.disabled) return;
      addMessage('user', prompt);
      promptBox.value = '';
      send.disabled = true;
      const waiting = addMessage('assistant', '');
      waiting.querySelector('.bubble').innerHTML = '<span class="typing" aria-label="Writing"><i></i><i></i><i></i></span>';
      try {
        const response = await fetch('/generate', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({prompt,
            max_new_tokens:Number(document.querySelector('#tokens').value),
            temperature:Number(document.querySelector('#temperature').value)})
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || 'Generation failed.');
        waiting.querySelector('.bubble').textContent = result.text.slice(prompt.length) || '…';
      } catch (error) {
        waiting.classList.add('error');
        waiting.querySelector('.bubble').textContent = error.message;
      } finally { send.disabled = false; promptBox.focus(); }
    });
  </script>
</body>
</html>'''


class AttentionHead(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        _, time, channels = x.shape
        key, query = self.key(x), self.query(x)
        weights = query @ key.transpose(-2, -1) * channels ** -0.5
        weights = weights.masked_fill(self.tril[:time, :time] == 0, float("-inf"))
        weights = self.dropout(F.softmax(weights, dim=-1))
        return weights @ self.value(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([
            AttentionHead(n_embd, head_size, block_size, dropout) for _ in range(n_head)
        ])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        joined = torch.cat([head(x) for head in self.heads], dim=-1)
        return self.dropout(self.proj(joined))


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.sa = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        return x + self.ffwd(self.ln2(x))


class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout=0.0):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[
            TransformerBlock(n_embd, n_head, block_size, dropout) for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        _, time = idx.shape
        positions = torch.arange(time, device=idx.device)
        x = self.token_embedding_table(idx) + self.position_embedding_table(positions)
        return self.lm_head(self.ln_f(self.blocks(x)))


class TextGenerator:
    def __init__(self, checkpoint_path):
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Saved model not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
        self.chars = checkpoint["chars"]
        self.stoi = {char: index for index, char in enumerate(self.chars)}
        self.itos = {index: char for index, char in enumerate(self.chars)}
        state = checkpoint["model"]
        n_embd = state["token_embedding_table.weight"].shape[1]
        block_size = state["position_embedding_table.weight"].shape[0]
        n_layer = 1 + max(int(key.split(".")[1]) for key in state if key.startswith("blocks."))
        n_head = 1 + max(int(key.split(".")[4]) for key in state
                         if key.startswith("blocks.0.sa.heads.") and key.endswith("key.weight"))
        self.block_size = block_size
        self.model = GPTLanguageModel(len(self.chars), n_embd, n_head, n_layer,
                                      block_size).to(DEVICE)
        self.model.load_state_dict(state)
        self.model.eval()
        self.lock = threading.Lock()
        print(f"Loaded {n_layer}-layer checkpoint on {DEVICE} ({len(self.chars)} characters).")

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens, temperature):
        unsupported = sorted(set(prompt) - set(self.stoi))
        if unsupported:
            shown = " ".join(repr(char) for char in unsupported[:8])
            raise ValueError(f"The prompt contains characters outside the model vocabulary: {shown}")
        ids = [self.stoi[char] for char in prompt] or [0]
        idx = torch.tensor([ids], dtype=torch.long, device=DEVICE)
        generated = []
        with self.lock:
            for _ in range(max_new_tokens):
                logits = self.model(idx[:, -self.block_size:])[:, -1, :]
                probabilities = F.softmax(logits / temperature, dim=-1)
                next_id = torch.multinomial(probabilities, num_samples=1)
                idx = torch.cat((idx, next_id), dim=1)
                generated.append(self.itos[next_id.item()])
        return prompt + "".join(generated), len(generated)


def make_handler(generator):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/shakespeare.png":
                image_path = os.path.join(HERE, "William-Shakespeare-1.png")
                if not os.path.isfile(image_path):
                    self.send_error(404)
                    return
                with open(image_path, "rb") as image_file:
                    body = image_file.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path != "/":
                self.send_error(404)
                return
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/generate":
                self.send_json(404, {"error": "Not found."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size > 100_000:
                    self.send_json(413, {"error": "Request is too large."})
                    return
                request = json.loads(self.rfile.read(size))
                prompt = request.get("prompt", "")
                count = request.get("max_new_tokens", 300)
                temperature = request.get("temperature", 0.9)
                if not isinstance(prompt, str):
                    raise ValueError("Prompt must be text.")
                if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 1000:
                    raise ValueError("New characters must be between 1 and 1000.")
                if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0.1 <= temperature <= 2:
                    raise ValueError("Temperature must be between 0.1 and 2.")
                text, generated = generator.generate(prompt, count, float(temperature))
                self.send_json(200, {"text": text, "generated": generated})
            except (ValueError, json.JSONDecodeError) as error:
                self.send_json(400, {"error": str(error)})
            except Exception as error:
                self.send_json(500, {"error": f"Generation failed: {error}"})

        def send_json(self, status, value):
            body = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            print(f"[{self.log_date_time_string()}] {fmt % args}")

    return Handler


def main():
    generator = TextGenerator(CHECKPOINT_PATH)
    server = ThreadingHTTPServer((HOST, PORT), make_handler(generator))
    print(f"Mini GPT is ready at http://{HOST}:{PORT} (device: {DEVICE}). Press Ctrl+C to stop.")
    try:
        webbrowser.open(f"http://{HOST}:{PORT}")
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Mini GPT.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
