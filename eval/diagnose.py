"""
diagnose CHECKPOINTS OUTPUTS WALL_MS DIAGNOSTIC METRICS: one round's learning curve and the final
model's breakdown, on the diagnostic text, and its training curve, from its own log, as one JSON
object on stdout (plans 16e and 29c of pi-autoresearch-serverless).

Locked, and run as the scorer once for each side's first measured round, after the measurement
(design §8.3): agents see what it prints, under the names `[diagnose]` gives, so it scores only the
diagnostic text, in $DIAGNOSTIC, which nothing selects on and no round can read; never val, and it
isn't given $SECRET. Its models run in onnxruntime, as data, never the candidate's code.

- The curves: each snapshot of $CHECKPOINTS that counts (evallib.snapshots), then the final model,
  $OUTPUTS/model.onnx, scored once each on the diagnostic text's first CURVE_TOKENS tokens, and drawn
  against two x (plan 16f): `bpb_time`, seconds since the round's start, the snapshot's name, and the
  round's wall time, $WALL_MS, for the final model; `bpb_tokens`, the tokens each model says it trained
  on, in its metadata, leaving out a model that says none, or no more than the point before it.
- The values `bpb_pos_<lo>_<hi>`: the final model's bits per byte on DIAGNOSTIC_TOKENS tokens, over
  the targets at positions lo..hi of their rows: whether the model uses its context.
- The training curves (plan 29c): the loss the round logged at each step in $METRICS/train.jsonl,
  in nats per token, as the mean of each of at most MAX_POINTS runs of consecutive steps, drawn
  against the same two x: `train_loss_time`, the steps' mean seconds since the round's start, and
  `train_loss_tokens`, their mean tokens trained. The log is the round's own report, which a
  candidate could forge or leave out: at most MAX_LINES lines of at most MAX_LINE bytes are read,
  a line that isn't a step past the last one taken, by its step, time and tokens, with a finite
  loss, is skipped, and no log gives empty curves.

Why it skips a snapshot, and how long each took, go to stderr, the owner's diagnose.log.
"""

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # the locked eval/, root's
import evallib  # noqa: E402

# The positions of a row's targets each value covers, [lo, hi).
BUCKETS = ((0, 64), (64, 256), (256, evallib.rules.T_EVAL))
# The training log's bounds, and a curve's points, as the harness takes them.
MAX_LINES = 2**20
MAX_LINE = 4096
MAX_POINTS = 64
# Numbers past this aren't exact as floats.
MAX_EXACT = 2**53


def say(message):
    print(f"diagnose: {message}", file=sys.stderr, flush=True)


def by_tokens(curve, name, tokens, bpb):
    """Adds a model's point to the curve by tokens trained, if it says how many, more than the point
    before it, so that x stays strictly increasing; else says why not."""
    if tokens is None:
        say(f"{name}: no tokens trained in its metadata, so not on bpb_tokens")
    elif curve and tokens <= curve[-1][0]:
        say(f"{name}: {tokens} tokens trained, no more than the point before, so not on bpb_tokens")
    else:
        curve.append([tokens, bpb])


def whole(v):
    """Whether `v` is a whole number a float holds exactly."""
    return type(v) is int and 0 <= v < MAX_EXACT


def training_log(metrics):
    """The steps logged in METRICS/train.jsonl, as (ms, tokens, loss): each a line whose step, ms and
    tokens are past the last step taken's, with a finite loss; any other line skipped."""
    taken, last = [], (0, -1, -1)
    try:
        f = open(os.path.join(metrics, "train.jsonl"), "rb")
    except OSError:
        return taken
    with f:
        for _ in range(MAX_LINES):
            line = f.readline(MAX_LINE + 1)
            if not line:
                break
            if len(line) > MAX_LINE:
                while line and not line.endswith(b"\n"):
                    line = f.readline(MAX_LINE + 1)
                continue
            try:
                record = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if not isinstance(record, dict):
                continue
            step, ms, tokens, loss = (record.get(k) for k in ("step", "ms", "tokens", "loss"))
            if not all(whole(v) for v in (step, ms, tokens)) or type(loss) not in (int, float):
                continue
            if not (step > last[0] and ms > last[1] and tokens > last[2]):
                continue
            try:
                loss = float(loss)
            except OverflowError:
                continue
            if math.isfinite(loss):
                taken.append((ms, tokens, loss))
                last = (step, ms, tokens)
    return taken


def training_curves(log):
    """`train_loss_time` and `train_loss_tokens` of a training log: the means of at most MAX_POINTS
    runs of consecutive steps, of equal counts give or take one; a run whose losses overflow is left
    out."""
    n = len(log)
    k = min(n, MAX_POINTS)
    by_time, by_tokens_trained = [], []
    for i in range(k):
        run = log[i * n // k : (i + 1) * n // k]
        total = 0.0
        for _, _, loss in run:
            total += loss
        mean = total / len(run)
        if math.isfinite(mean):
            by_time.append([sum(ms for ms, _, _ in run) / len(run) / 1000, mean])
            by_tokens_trained.append([sum(t for _, t, _ in run) / len(run), mean])
    return by_time, by_tokens_trained


def main(argv):
    if len(argv) != 5 or not argv[2].isdigit():
        print("usage: diagnose CHECKPOINTS OUTPUTS WALL_MS DIAGNOSTIC METRICS", file=sys.stderr)
        return 2
    checkpoints, outputs, wall_ms, diagnostic, metrics = argv[0], argv[1], int(argv[2]), argv[3], argv[4]
    t = evallib.rules.T_EVAL
    enc, bos = evallib.tokenizer()
    nbytes = evallib.token_bytes(enc)
    tokens = evallib.stream(enc, bos, evallib.documents(diagnostic, "diagnostic"), evallib.DIAGNOSTIC_TOKENS)
    rows = evallib.chunks(tokens, t)
    curve_rows = evallib.chunks(tokens[: evallib.CURVE_TOKENS], t)
    try:
        final = evallib.read_model(outputs)
        sess = evallib.session(final)
    except evallib.Refused as e:
        say(f"the final model: {e}")
        return 1
    by_time, by_tokens_trained = [], []
    for ms, tokens, data in evallib.snapshots(checkpoints, wall_ms, final, say):
        started = time.monotonic()
        try:
            bpb = evallib.bits_per_byte(evallib.session(data), curve_rows, nbytes)
        except evallib.Refused as e:
            say(f"{ms}.onnx: {e}")
            continue
        by_time.append([ms / 1000, bpb])
        by_tokens(by_tokens_trained, f"{ms}.onnx", tokens, bpb)
        say(f"{ms} ms, {tokens} tokens: {bpb:.6f} ({time.monotonic() - started:.1f} s)")
    started = time.monotonic()
    bpb = evallib.bits_per_byte(sess, curve_rows, nbytes)
    tokens = evallib.examine(final)[1]
    by_time.append([wall_ms / 1000, bpb])
    by_tokens(by_tokens_trained, "model.onnx", tokens, bpb)
    nats, total = evallib.nats_by_position(sess, rows, nbytes)
    values = {
        f"bpb_pos_{lo}_{hi - 1}": float(nats[lo:hi].sum() / (math.log(2) * total[lo:hi].sum())) for lo, hi in BUCKETS
    }
    say(f"the final model, {wall_ms} ms, {tokens} tokens: {bpb:.6f}; by position {values} ({time.monotonic() - started:.1f} s)")
    log = training_log(metrics)
    train_by_time, train_by_tokens = training_curves(log)
    say(f"the training log: {len(log)} steps, {len(train_by_time)} points")
    curves = {
        "bpb_time": by_time,
        "bpb_tokens": by_tokens_trained,
        "train_loss_time": train_by_time,
        "train_loss_tokens": train_by_tokens,
    }
    print(json.dumps({"curves": curves, "values": values}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
