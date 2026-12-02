"""
Draw docs/model.svg: the model's structure and where every tensor recorded by the telemetry sits.

    python docs/make_model_diagram.py        # rewrites docs/model.svg

The drawing is hand-laid-out to match instab/model.py and the names written to
stats/tensors_*.parquet. If you change the model or the telemetry names, update this script
(tests/test_model_diagram.py checks that every recorded tensor name appears in the diagram).
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent / "model.svg"

W, H = 1520, 1660
MONO = "DejaVu Sans Mono, Menlo, Consolas, monospace"
SANS = "Helvetica, Arial, sans-serif"

# Palette (light background; the SVG has its own white background so it reads on any page)
C = {
    "fp8": ("#FDE8D4", "#D9731F"),       # FP8 matmul: fill, stroke
    "bf16": ("#DDEBFA", "#2F6DB5"),      # bf16 matmul / embedding lookup
    "op": ("#F2F2F2", "#8C8C8C"),        # parameter-free operation
    "learn": ("#EEE5F8", "#7A4BB0"),     # small learned scalars / gates
    "tag": "#0E7C72",                    # telemetry tag (tensors_*.parquet)
    "scalar": "#0E7C72",                 # per-step scalar (scalars_*.parquet)
    "ink": "#1F1F1F",
    "muted": "#555555",
    "stream": "#2B2B2B",
}

out: list[str] = []


def t(x, y, s, size=13, weight="normal", color=None, anchor="start", font=SANS, style=""):
    out.append(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{weight}" '
               f'fill="{color or C["ink"]}" text-anchor="{anchor}" {style}>{escape(s)}</text>')


def rect(x, y, w, h, fill, stroke, rx=8, dash=None, sw=1.5):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
               f'stroke-width="{sw}"{d}/>')


def line(x1, y1, x2, y2, color=None, sw=1.6, arrow=True, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = ' marker-end="url(#arrow)"' if arrow else ""
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color or C["ink"]}" stroke-width="{sw}"{d}{m}/>')


def path(d, color=None, sw=1.6, arrow=True, dash=None):
    dd = f' stroke-dasharray="{dash}"' if dash else ""
    m = ' marker-end="url(#arrow)"' if arrow else ""
    out.append(f'<path d="{d}" fill="none" stroke="{color or C["ink"]}" stroke-width="{sw}"{dd}{m}/>')


def mono_w(s, size=11):
    return len(s) * size * 0.61


def tag(x, y, s, scalar=False):
    """A telemetry tag. Solid teal: a row kind in tensors_*.parquet. Outlined: a column in scalars_*.parquet."""
    w = mono_w(s) + 12
    if scalar:
        out.append(f'<rect x="{x}" y="{y}" width="{w:.0f}" height="18" rx="9" fill="#FFFFFF" stroke="{C["scalar"]}" '
                   f'stroke-width="1.4" stroke-dasharray="3 2"/>')
        t(x + 6, y + 13, s, 11, color=C["scalar"], font=MONO)
    else:
        out.append(f'<rect x="{x}" y="{y}" width="{w:.0f}" height="18" rx="9" fill="{C["tag"]}"/>')
        t(x + 6, y + 13, s, 11, "bold", "#FFFFFF", font=MONO)
    return x + w + 5


def tags(x, y, names, scalar=False):
    for n in names:
        x = tag(x, y, n, scalar)
    return x


def box(x, y, w, h, kind, title, lines=(), mono_lines=()):
    fill, stroke = C[kind]
    rect(x, y, w, h, fill, stroke)
    t(x + 10, y + 19, title, 13.5, "bold")
    yy = y + 19
    for s in lines:
        yy += 16
        t(x + 10, yy, s, 12, color=C["muted"])
    for s in mono_lines:
        yy += 15
        t(x + 10, yy, s, 11, color=C["ink"], font=MONO)


def plus(x, y):
    out.append(f'<circle cx="{x}" cy="{y}" r="11" fill="#FFFFFF" stroke="{C["stream"]}" stroke-width="2"/>')
    t(x, y + 5.5, "+", 18, "bold", anchor="middle")


# =============================================================================================
out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
out.append('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#1F1F1F"/></marker></defs>')
rect(0, 0, W, H, "#FFFFFF", "#FFFFFF", rx=0)

t(30, 38, "The model, and where every recorded tensor lives", 24, "bold")
t(30, 62, "nanoChat GPT as implemented in instab/model.py. Sizes are for the default config: depth 8, width 512, "
          "4 attention heads of 128, MLP width 2048, vocab 8192, context T = 1024 tokens.", 13, color=C["muted"])
t(30, 80, "Read top to bottom: this is the forward pass for one sequence of T tokens. Teal tags mark what the "
          "telemetry records, labelled with their 'kind'.", 13, color=C["muted"])

# ---------------------------------------------------------------------------------------------
# Main column: forward pass
SX = 120          # x of the residual stream
BX = 190          # left edge of branch boxes
RX = 860          # right edge of the main column

box(40, 100, 470, 52, "op", "Input: token ids  [T]",
    ["text is cut into sub-word pieces ('tokens'); each is an integer id < 8192"])
line(SX, 152, SX, 172)
box(40, 172, 470, 66, "bf16", "Token embedding (lookup table)",
    ["each id picks one learned row: T vectors of width 512"],
    ["transformer.wte.weight  [8192 x 512]"])
line(SX, 238, SX, 258)
box(40, 258, 470, 82, "learn", "RMSNorm, then smear",
    ["normalise each vector to unit size; then add a little of the",
     "previous token's vector to each token (a learned, gated amount)"],
    ["smear_gate.weight [1 x 24]   smear_lambda [1]"])
line(SX, 340, SX, 372)
t(SX + 14, 362, "x  (this is x0; kept for every block)", 12, color=C["muted"])

# Block container (its height is fixed by the layout below: BY1 is computed there and the
# container is inserted at this position in the drawing order)
BY0 = 372
container_at = len(out)
t(SX + 16, BY0 + 24, "Block i   (repeated depth = 8 times: i = 0, 1, ..., 7; tensor names transformer.h.i.*)", 15, "bold")
t(SX + 16, BY0 + 42, "Same structure in every block, own weights. Thick line = the residual stream: each block "
                     "reads it and adds its result back.", 12, color=C["muted"])

# mixing with x0
my = BY0 + 64
rect(SX - 70, my, 660, 44, *C["learn"])
t(SX - 60, my + 18, "Mix in x0:   x  <-  resid_lambdas[i] * x  +  x0_lambdas[i] * x0", 13, "bold")
t(SX - 60, my + 35, "resid_lambdas [depth]   x0_lambdas [depth]   (one learned number per block each)", 11, font=MONO)

# ---- attention branch
ay = BY0 + 130
t(BX, ay, "ATTENTION: each token gathers information from earlier tokens", 13, "bold", C["fp8"][1])
path(f"M{SX},{ay + 22} H{BX}")
box(BX, ay + 8, 100, 30, "op", "RMSNorm")
# q, k, v
qy = ay + 58
names = [("c_q", "query: what am I looking for?"), ("c_k", "key: what do I contain?"),
         ("c_v", "value: what do I pass on?")]
for j, (n, what) in enumerate(names):
    x = BX + j * 225
    box(x, qy, 215, 70, "fp8", f"{n}  (FP8 linear 512 -> 512)", [what], [f"transformer.h.i.attn.{n}"])
    tags(x + 2, qy + 74, ["act_in", "w_q", "grad_out"])
path(f"M{BX + 50},{ay + 38} V{qy}")
path(f"M{BX + 50},{ay + 48} H{BX + 225 + 50} V{qy}")
path(f"M{BX + 275},{ay + 48} H{BX + 450 + 50} V{qy}")

# value embeddings (odd blocks)
vy = qy + 104
box(BX + 450, vy, 215, 128, "learn", "+ value embedding",
    ["blocks 1, 3, 5, 7 only: a second token", "lookup, gated, added to v"],
    ["value_embeds.i.weight", "  [8192 x 512]", "transformer.h.i.attn", "  .ve_gate.weight [4 x 12]"])
line(BX + 557, qy + 94, BX + 557, vy)

# rope + qk norm
box(BX, vy, 420, 66, "op", "Rotary position encoding, then QK-norm",
    ["q and k are rotated by an angle set by the token's position,",
     "then normalised and scaled by 1.2 (stops scores growing)"])
line(BX + 100, qy + 94, BX + 100, vy)
line(BX + 315, qy + 94, BX + 315, vy)

# attention scores
sy = vy + 144
box(BX, sy, 665, 70, "op", "Attention, separately in each of the 4 heads (128 numbers each)",
    ["score = q . k / sqrt(128) for every earlier token (later ones are masked out); softmax turns",
     "scores into weights summing to 1; output = weighted sum of the earlier tokens' v vectors"])
tags(BX + 300, sy + 74, ["attn.i  -> kind attn  (max score, entropy)"])
line(BX + 210, vy + 66, BX + 210, sy)
line(BX + 557, vy + 128, BX + 557, sy)

# c_proj
py = sy + 104
box(BX, py, 270, 70, "fp8", "c_proj  (FP8 linear 512 -> 512)",
    ["merges the heads' outputs"], ["transformer.h.i.attn.c_proj"])
tags(BX + 2, py + 74, ["act_in", "w_q", "grad_out"])
line(BX + 135, sy + 70, BX + 135, py)
add1 = py + 112
path(f"M{BX + 280},{py + 35} H{BX + 300} V{add1} H{SX + 13}")
plus(SX, add1)

# ---- MLP branch
my2 = add1 + 40
t(BX, my2, "MLP: processes each token on its own (no mixing between tokens)", 13, "bold", C["fp8"][1])
path(f"M{SX},{my2 + 40} H{BX}")
box(BX, my2 + 24, 100, 30, "op", "RMSNorm")
fy = my2 + 14
box(BX + 115, fy, 205, 70, "fp8", "c_fc  (FP8, 512 -> 2048)", ["'up' projection"], ["transformer.h.i.mlp.c_fc"])
tags(BX + 117, fy + 74, ["act_in", "w_q", "grad_out"])
line(BX + 100, my2 + 39, BX + 115, my2 + 39)
box(BX + 338, fy + 12, 76, 46, "op", "relu²", ["max(0,x)²"])
line(BX + 320, my2 + 39, BX + 338, my2 + 39)
box(BX + 432, fy, 220, 70, "fp8", "c_proj  (FP8, 2048 -> 512)", ["'down' projection"], ["transformer.h.i.mlp.c_proj"])
tags(BX + 434, fy + 74, ["act_in", "w_q", "grad_out"])
line(BX + 414, my2 + 39, BX + 432, my2 + 39)
add2 = fy + 120
path(f"M{BX + 652},{fy + 35} H{BX + 668} V{add2} H{SX + 13}")
plus(SX, add2)

# after the block
ry = add2 + 32
tags(SX + 14, ry - 9, ["resid.i  -> kind resid  (the stream after block i)"])
t(SX + 14, ry + 26, "After block depth/2 (= block 4) a copy of the stream is kept as x_backout.", 12, color=C["muted"])
BY1 = ry + 42
out.insert(container_at, f'<rect x="26" y="{BY0}" width="{RX - 16}" height="{BY1 - BY0}" rx="12" fill="#FAFAFA" '
                         f'stroke="#444444" stroke-width="1.6" stroke-dasharray="7 5"/>'
                         f'<line x1="{SX}" y1="{BY0}" x2="{SX}" y2="{BY1}" stroke="{C["stream"]}" stroke-width="5"/>')

# ---------------------------------------------------------------------------------------------
# After the blocks
y = BY1
line(SX, y, SX, y + 22)
box(40, y + 22, 470, 64, "learn", "Backout, then RMSNorm",
    ["x <- x - backout_lambda * x_backout  (subtract part of the mid-network state)"],
    ["backout_lambda [1]"])
line(SX, y + 86, SX, y + 106)
box(40, y + 106, 470, 82, "bf16", "lm_head: output layer (512 -> 8192)",
    ["a score (logit) for every possible next token. bf16, not FP8,",
     "unless fp8.include lists \"lm_head\" (failure family B)"],
    ["lm_head.weight  [8192 x 512]"])
tags(300, y + 190, ["logits_absmax", "logits_rms"], scalar=True)
line(SX, y + 188, SX, y + 216)
box(40, y + 216, 470, 46, "op", "Soft cap: logits <- 15 * tanh(logits / 15)", ["keeps every score within (-15, 15)"])
line(SX, y + 262, SX, y + 282)
box(40, y + 282, 470, 64, "op", "Loss: cross-entropy with the actual next token",
    ["small when the model gave the right next token a high probability;", "averaged over all T tokens"])
tags(48, y + 350, ["loss", "z_max", "z_mean"], scalar=True)

box(530, y + 22, 330, 276, "op", "Then, every training step:",
    ["1. Forward pass (this page, top to bottom)",
     "   gives the loss.",
     "2. Backward pass (bottom to top): the gradient",
     "   of the loss flows back through every layer.",
     "   Each FP8 layer rounds its incoming gradient",
     "   to FP8: recorded as grad_out, from block 7",
     "   back to block 0.",
     "3. Optimiser step: every parameter is changed",
     "   a little to lower the loss. Recorded per",
     "   parameter as weight, grad, update, opt_m,",
     "   opt_v (see right).",
     "A NaN/Inf anywhere shows up as nonfinite > 0;",
     "the first such row in execution order (idx)",
     "is where the failure started."])

# =============================================================================================
# Right column: explanations
X0 = 900
PW = W - X0 - 30


def panel(y, h, title):
    rect(X0, y, PW, h, "#FFFFFF", "#BBBBBB", rx=10)
    t(X0 + 14, y + 24, title, 15, "bold")
    return y + 24


# --- primer
y = panel(100, 236, "New to transformers? The idea in five lines")
for s in ["1. Text is split into tokens; each token becomes a vector of 512",
          "   numbers (its embedding).",
          "2. These vectors flow down the residual stream through 8 identical",
          "   blocks. Each block reads the stream and adds a correction to it.",
          "3. In each block, attention lets every token gather information from",
          "   earlier tokens (the only place tokens interact); the MLP then",
          "   processes each token on its own.",
          "4. The output layer turns each vector into scores for the next token.",
          "5. Training nudges every weight so the true next token gets a higher",
          "   score. Almost all the arithmetic is in the orange matrix multiplies,",
          "   which is why they are the ones that run in FP8."]:
    y += 17
    t(X0 + 14, y, s, 12.5)

# --- FP8 linear close-up
y0 = 352
y = panel(y0, 340, "Inside one FP8 linear layer (orange boxes; 6 per block)")
t(X0 + 14, y + 20, "Forward:  Y = X W^T", 13, "bold")
bx = X0 + 14
rect(bx, y + 32, 180, 40, *C["op"])
t(bx + 8, y + 50, "X activations [T x 512]", 11, font=MONO)
t(bx + 8, y + 64, "-> round to FP8 e4m3", 11, color=C["muted"])
tag(bx, y + 76, "act_in")
rect(bx + 205, y + 32, 180, 40, *C["op"])
t(bx + 213, y + 50, "W weight (fp32 master)", 11, font=MONO)
t(bx + 213, y + 64, "-> round to FP8 e4m3", 11, color=C["muted"])
tag(bx + 205, y + 76, "w_q")
rect(bx + 410, y + 32, 148, 40, *C["fp8"])
t(bx + 418, y + 50, "matrix multiply", 11, "bold")
t(bx + 418, y + 64, "-> Y, passed on", 11, color=C["muted"])
line(bx + 180, y + 52, bx + 203, y + 52)
line(bx + 385, y + 52, bx + 408, y + 52)
t(X0 + 14, y + 124, "Backward:  G = dLoss/dY arrives from the layer above", 13, "bold")
rect(bx, y + 136, 190, 40, *C["op"])
t(bx + 8, y + 154, "G gradient [T x 512]", 11, font=MONO)
t(bx + 8, y + 168, "-> round to FP8 e5m2", 11, color=C["muted"])
tag(bx, y + 180, "grad_out")
rect(bx + 230, y + 136, 328, 40, *C["fp8"])
t(bx + 238, y + 154, "dX = G W  (passed down)", 11, font=MONO)
t(bx + 238, y + 168, "dW = G^T X  (the weight's gradient)", 11, font=MONO)
line(bx + 190, y + 156, bx + 228, y + 156)
for k, s in enumerate(["act_in, w_q and grad_out are measured on the exact values being rounded:",
                       "scale (the FP8 scale used), sat_frac (share clipped at the FP8 maximum),",
                       "underflow_frac (share rounded to zero), qerr (relative rounding error),",
                       "plus rms, absmax, kurt, chan_ratio and nonfinite.",
                       "These rows are named after the layer, without '.weight', e.g.",
                       "transformer.h.3.attn.c_q with kind act_in."]):
    t(X0 + 14, y + 222 + 16 * k, s, 12, font=MONO if k == 5 else SANS)

# --- parameter rows
y0 = 708
y = panel(y0, 206, "Every parameter also gets five rows (names end in .weight)")
rows = [("weight", "its values after this step"),
        ("grad", "its gradient this step"),
        ("update", "the change the optimiser applied this step"),
        ("opt_m", "optimiser momentum (AdamW exp_avg / Muon momentum)"),
        ("opt_v", "optimiser 2nd moment (AdamW exp_avg_sq / Muon's small factored one)")]
for k, (kind, what) in enumerate(rows):
    tag(X0 + 14, y + 10 + 22 * k, kind)
    t(X0 + 84, y + 23 + 22 * k, what, 12)
t(X0 + 14, y + 134, "Muon updates the orange matrices; AdamW updates everything else", 12, color=C["muted"])
t(X0 + 14, y + 150, "(embeddings, lm_head, gates, lambdas). Parameters with no gradient", 12, color=C["muted"])
t(X0 + 14, y + 166, "yet have no opt_m / opt_v rows.", 12, color=C["muted"])

# --- name lookup table
y0 = 930
table = [
    ("transformer.h.i.attn.c_q / c_k / c_v", "block i, attention: query / key / value"),
    ("transformer.h.i.attn.c_proj", "block i, attention output"),
    ("transformer.h.i.mlp.c_fc", "block i, MLP up-projection"),
    ("transformer.h.i.mlp.c_proj", "block i, MLP down-projection"),
    ("transformer.h.i.attn.ve_gate", "block i (odd), value-embedding gate"),
    ("value_embeds.i", "block i (odd), value-embedding table"),
    ("attn.i", "block i, attention scores  (kind attn)"),
    ("resid.i", "stream after block i  (kind resid)"),
    ("transformer.wte", "token embedding table"),
    ("lm_head", "output layer"),
    ("smear_gate, smear_lambda", "smear (after the embedding)"),
    ("resid_lambdas, x0_lambdas", "per-block mixing numbers (all blocks)"),
    ("backout_lambda", "backout (before the output layer)"),
]
y = panel(y0, 70 + 21 * len(table) + 118, "Where is a tensor? Look up its name")
t(X0 + 14, y + 20, "name in tensors_*.parquet (i = the layer column)", 12, "bold")
t(X0 + 330, y + 20, "where it is in the diagram", 12, "bold")
for k, (n, where) in enumerate(table):
    yy = y + 42 + 21 * k
    if k % 2 == 0:
        rect(X0 + 8, yy - 15, PW - 16, 21, "#F4F7F7", "#F4F7F7", rx=3, sw=0)
    t(X0 + 14, yy, n, 11, font=MONO)
    t(X0 + 330, yy, where, 12)
yy = y + 42 + 21 * len(table) + 8
for k, s in enumerate(["Kinds: act_in, w_q, grad_out  -> the FP8 layer itself (name without .weight)",
                       "       weight, grad, update, opt_m, opt_v  -> a parameter (name + .weight)",
                       "       attn, resid  -> attention scores / residual stream of block i",
                       "Within one step, idx increases in execution order: forward (block 0 ->",
                       "7), backward (block 7 -> 0), then parameters. layer = -1 means 'not in a",
                       "block'. Per-step scalars (dashed tags) are in scalars_*.parquet."]):
    t(X0 + 14, yy + 16 * k, s, 11.5, font=MONO if k < 3 else SANS, color=C["ink"] if k < 3 else C["muted"])

# --- legend
y0 = 930 + 70 + 21 * len(table) + 118 + 16
y = panel(y0, 170, "Legend")
items = [("fp8", "FP8 matrix multiply (6 per block: 48 at depth 8)"),
         ("bf16", "bf16 matrix multiply or lookup table (not FP8)"),
         ("learn", "small learned numbers / gates (AdamW)"),
         ("op", "operation without weights")]
for k, (kind, what) in enumerate(items):
    rect(X0 + 14, y + 10 + 24 * k, 34, 18, *C[kind], rx=4)
    t(X0 + 58, y + 24 + 24 * k, what, 12)
xx = tag(X0 + 14, y + 112, "act_in")
t(xx + 4, y + 125, "row kind in tensors_*.parquet", 12)
xx = tag(X0 + 280, y + 112, "loss", scalar=True)
t(xx + 4, y + 125, "column in scalars_*.parquet", 12)

out.append("</svg>")

if __name__ == "__main__":
    OUT.write_text("\n".join(out) + "\n")
    print(f"wrote {OUT}")
