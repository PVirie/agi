"""
Hybrid RNN Attention, trained by supervised learning on the group word problems.

 External out         All past external out attention with soft bandwidth
  ^                          V
State          >           State               > ...

This model is a culminating architecture that combines RNN-based state updates with attention over all past external outputs,
allowing for flexible context aggregation while maintaining a soft bandwidth constraint.
At each step, the model reads the current memory and attention over past external outputs,
and outputs external out but keep it in the memory for future attention,
the passes the state to the next step as memory.

Unlike transformer which attention to infinite context,
this model only allows finite amount of context to be attended to.
During the training this finite is relaxed but regularized to encourage the model to focus on a limited context:
sum attention weight = N; 0 <= individual attention weight <= 1

The model shares weight at each step similar to RNN cell.

The input provided as a fix sequence of context that the attention module can select from at each step.
See implementations/networks/torch/policy/word_87_core.py.

Flow
  1. If the experiment already holds trained weights, skip training (--reset deletes the experiment and retrains).
     An interrupted run resumes from {experiment}/training_state.pt.
  2. Evaluate on the test set (length-k words unseen in training) and on a sample of the train set per word length,
     with the hard top-N reads (the finite-context model) and the soft reads it was trained with.
  3. Write {experiment}/report.md and report.json (artifacts/experiments/... on the host).

Run inside docker (APP_ROOT), e.g.
  ./run_manual.sh torch-cuda tasks/word_87.py --task tagging --group A5 --length 10
"""
import os
import sys
import json
import time
import math
import random
import shutil
import logging
import argparse
from collections import Counter

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

APP_ROOT = os.getenv("APP_ROOT", "/app")

from utilities.word_problem.environments import TOKEN_PAD
from utilities.word_problem.prepare_data import load_dataset, IGNORE_INDEX
from utilities.episode_recorder import Episode_Recorder
from implementations.networks.torch.policy.word_87_core import Word_87_Core

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_NAME = "word_87_core"
TRAINING_STATE = "training_state.pt"
TRAINING_INFO = "training_info.json"
TRAINING_COLUMNS = ["step", "epoch", "lr", "focus_coef", "train_ce", "train_focus_entropy", "train_accuracy", "train_success",
                    "monitor_hard_accuracy", "monitor_hard_success", "words_per_second"]


def to_device(split):
    # the whole set lives on the device, so batches are index slices with no loader in the way;
    # int16 holds every token and class id (and IGNORE_INDEX) at a quarter of int64's memory
    return {
        "inputs": torch.from_numpy(split["inputs"].astype(np.int16)).to(device),
        "targets": torch.from_numpy(split["targets"].astype(np.int16)).to(device),
        "lengths": split["lengths"].astype(np.int64),  # host copy, for bucketing
    }


def length_batches(lengths, batch_size, generator=None, shuffle=True):
    """
    Batches of equal-length words, so each batch is cut to its words' length and runs only that many recurrent steps
    (the core reads pads as nothing and a step only reads earlier outputs, so cutting the pad tail changes no output).
    returns the word order (int64 tensor) and the batches as (start, end, length) slices of it
    """
    order, batches, start = [], [], 0
    for length in np.unique(lengths):
        index = torch.from_numpy(np.flatnonzero(lengths == length))
        if shuffle:
            index = index[torch.randperm(len(index), generator=generator)]
        for chunk in index.split(batch_size):
            order.append(chunk)
            batches.append((start, start + len(chunk), int(length)))
            start += len(chunk)
    order = torch.cat(order)
    if shuffle:
        batches = [batches[i] for i in torch.randperm(len(batches), generator=generator).tolist()]
    return order, batches


def autocast():
    return torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None)


def learning_rate(step, total_steps):
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = min(1.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
    return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def focus_coefficient(step, total_steps):
    # penalizing diffuse reads from the start commits them before the task is learned; ramp it in
    ramp = args.focus_warmup * total_steps
    return args.focus_coef if ramp <= 0 else args.focus_coef * min(1.0, step / ramp)


def batch_tensors(data, index, length):
    """inputs (batch, length), targets moved to their answering steps and the steps inside each word (batch, steps)"""
    inputs = data["inputs"][index, :length]
    step_targets, step_mask = core.align_targets(inputs, data["targets"][index, :length], IGNORE_INDEX)
    return inputs, step_targets, step_mask


def latest_checkpoint(path):
    checkpoints = sorted(f for f in os.listdir(path) if f.startswith(CHECKPOINT_NAME) and f.endswith(".pth"))
    return os.path.join(path, checkpoints[-1]) if checkpoints else None


def save_training_state(path, state):
    # write then rename, so a run killed mid-save keeps the previous state
    torch.save(state, path + ".part")
    os.replace(path + ".part", path)


@torch.no_grad()
def evaluate(data, hard, batch_size, max_per_length=None, collect_reads=False, seed=0):
    """
    returns per-length and overall stats (Word_87_Core.summarize), plus top_mass: the share of a step's budget on its
    N largest weights (1 when the read is a hard selection);
    collect_reads: also the read counts (steps, heads, items) summed over words, and the words reaching each step;
                   items are inputs 0..width-1 then outputs by step, width the longest word
    """
    core.eval()
    lengths = data["lengths"]
    if max_per_length is not None:
        rng = np.random.default_rng(seed)
        keep = np.concatenate([
            rng.permutation(np.flatnonzero(lengths == length))[:max_per_length] for length in np.unique(lengths)
        ])
    else:
        keep = np.arange(len(lengths))
    order, batches = length_batches(lengths[keep], batch_size, shuffle=False)
    order = torch.from_numpy(keep)[order].to(device)

    per_length, top_mass = {}, {}
    reads, reached = None, None
    width = int(lengths.max())
    max_steps = core.num_steps_for(width)
    for start, end, length in batches:
        inputs, targets, step_mask = batch_tensors(data, order[start:end], length)
        with autocast():
            logits, focus_entropy, weights = model(inputs, hard=hard)
        _, totals = core.loss_from_outputs(logits, focus_entropy, targets, step_mask, ignore_index=IGNORE_INDEX)
        accumulated = per_length.setdefault(length, {key: torch.zeros_like(value) for key, value in totals.items()})
        for key, value in totals.items():
            accumulated[key] += value

        valid = step_mask[:, :, None].expand(-1, -1, core.num_heads)
        mass = weights.topk(min(core.bandwidth, weights.shape[-1]), dim=-1).values.sum(-1) / weights.sum(-1).clamp_min(1e-6)
        mass_sum, mass_count = top_mass.get(length, (0, 0))
        top_mass[length] = (mass_sum + (mass * valid).sum(), mass_count + valid.sum())

        if collect_reads:
            # place the batch's items in a common layout: inputs 0..width-1, then the outputs of steps 0..max_steps-1
            num_steps = weights.shape[1]
            layout = torch.zeros(*weights.shape[:3], width + max_steps, device=device)
            layout[..., :length] = weights[..., :length]
            layout[..., width: width + num_steps] = weights[..., length: length + num_steps]
            counts = (layout * step_mask[:, :, None, None]).sum(dim=0)
            if reads is None:
                reads = torch.zeros(max_steps, core.num_heads, width + max_steps, device=device)
                reached = torch.zeros(max_steps, device=device)
            reads[:num_steps] += counts
            reached[:num_steps] += step_mask.sum(dim=0)

    def finish(totals, mass):
        stats = Word_87_Core.summarize(totals)
        stats["top_mass"] = float(mass[0]) / max(float(mass[1]), 1)
        stats["words"] = int(totals["words"])
        return stats

    overall = {key: sum(t[key] for t in per_length.values()) for key in next(iter(per_length.values()))}
    overall_mass = (sum(m[0] for m in top_mass.values()), sum(m[1] for m in top_mass.values()))
    result = {
        "overall": finish(overall, overall_mass),
        "per_length": {int(length): finish(per_length[length], top_mass[length]) for length in sorted(per_length)},
    }
    if collect_reads:
        result["reads"] = reads.cpu().numpy()
        result["reached"] = reached.cpu().numpy()
    return result


def item_label(m, width, step=None, token=None):
    """x3: input 3, y2: step 2's output; relative (step and token given): inputs by the token, outputs by the step"""
    if m < width:
        return f"x{m}" if token is None else f"x[i{m - token:+d}]".replace("[i+0]", "[i]")
    return f"y{m - width}" if step is None else f"y[t{m - width - step:+d}]"


def read_patterns(reads, reached, answers, top=8):
    """
    From hard-read counts (steps, heads, width + steps) of words of one length (width tokens, answered at steps
    `answers`): per head the share of reads on inputs and the most read items relative to the step t and the token i
    it works towards, the next one it answers (x[i-1]: the token before it, y[t-1]: the previous step's output);
    per step the token it answers, if any, and its most read items with the share of words reading them.
    """
    width = len(answers)
    token_at = [next(i for i, a in enumerate(answers) if a >= t) for t in range(answers[-1] + 1)]
    heads = []
    for h in range(reads.shape[1]):
        relative = Counter()
        for t in range(len(token_at)):
            for m in np.flatnonzero(reads[t, h] > 0):
                relative[item_label(m, width, step=t, token=token_at[t])] += float(reads[t, h, m])
        total = max(float(reads[:, h].sum()), 1.0)
        per_step = []
        for t in range(len(token_at)):
            if reached[t] == 0:
                continue
            ranked = [m for m in np.argsort(-reads[t, h])[:3] if reads[t, h, m] > 0]
            per_step.append({
                "step": t, "answers": answers.index(t) if t in answers else None,
                "items": [(item_label(m, width), float(reads[t, h, m] / reached[t])) for m in ranked],
            })
        heads.append({
            "input_share": float(reads[:, h, :width].sum()) / total,
            "relative": [(label, count / total) for label, count in relative.most_common(top)],
            "per_step": per_step,
        })
    return heads


def write_report(path, report):
    with open(os.path.join(path, "report.json"), "w") as f:
        json.dump(report, f, indent=2)

    def metrics_row(name, stats):
        return (f"| {name} | {stats['words']} | {stats['accuracy']:.4f} | {stats['success']:.4f} | {stats['ce']:.4f} "
                f"| {stats['focus_entropy']:.4f} | {stats['top_mass']:.4f} |")

    header = "| | words | accuracy | success | ce | focus entropy | top-N mass |\n|---|---|---|---|---|---|---|"
    config = report["config"]
    lines = [
        f"# word_87: {config['task']} {config['group']}, k = {config['length']}",
        "",
        f"Generated {report['generated']}. accuracy: graded steps correct; success: every graded step of a word correct "
        f"(the papers' metric). {config['steps_per_token']:g} recurrent steps per token. "
        f"Hard: exactly the top-{config['bandwidth']} items per head (the finite-context model); "
        "soft: the relaxed reads it trains with. top-N mass: the share of a read's budget on its N largest weights.",
        "",
        "## Test (length-k words not in train)",
        "",
        header,
        metrics_row("hard", report["test"]["hard"]["overall"]),
        metrics_row("soft", report["test"]["soft"]["overall"]),
        "",
        "## Train sample by word length (hard)",
        "",
        header.replace("| |", "| length |", 1),
    ]
    lines += [metrics_row(str(length), stats) for length, stats in report["train"]["hard"]["per_length"].items()]
    lines += ["", "## What the hard reads attend to (test)", ""]
    for h, head in enumerate(report["read_patterns"]):
        lines += [
            f"### Head {h}",
            "",
            f"Reads on inputs: {head['input_share']:.1%}, on past outputs: {1 - head['input_share']:.1%}. "
            "Most read items, inputs relative to the token i the step works towards (x[i-1]: the token before it), "
            "outputs relative to the step t (y[t-1]: the previous step's output); share of the head's reads:",
            "",
            ", ".join(f"{label} {share:.1%}" for label, share in head["relative"]),
            "",
            "| step | answers token | most read items (share of words) |",
            "|---|---|---|",
        ]
        lines += [f"| {s['step']} | {'' if s['answers'] is None else s['answers']} | "
                  + ", ".join(f"{label} {share:.1%}" for label, share in s["items"]) + " |"
                  for s in head["per_step"]]
        lines.append("")
    training = report["training"]
    lines += [
        "## Training",
        "",
        f"{training.get('steps')} steps, {training.get('epochs_completed')} epochs completed, "
        f"{training.get('hours', 0):.2f} hours{' (stopped by --hours)' if training.get('stopped_by_time') else ''}; "
        f"{report['model']['parameters']:,} parameters. Dataset: {report['dataset']['num_train']} train / "
        f"{report['dataset']['num_test']} test words, train lengths {report['dataset']['train_lengths']}.",
        "",
        "```json",
        json.dumps(config, indent=2),
        "```",
        "",
    ]
    with open(os.path.join(path, "report.md"), "w") as f:
        f.write("\n".join(lines))


def train(train_data, monitor_data, experiment_path):
    state_path = os.path.join(experiment_path, TRAINING_STATE)
    recorder = Episode_Recorder(os.path.join(experiment_path, "training"), headers=TRAINING_COLUMNS)
    optimizer = torch.optim.AdamW(core.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                                  fused=device.type == "cuda")

    _, batches = length_batches(train_data["lengths"], args.batch_size, shuffle=False)
    steps_per_epoch = len(batches)
    total_steps = steps_per_epoch * args.epochs

    epoch, batch_index, step, elapsed = 0, 0, 0, 0.0
    if os.path.exists(state_path):
        state = torch.load(state_path, map_location=device)
        core.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epoch, batch_index, step, elapsed = state["epoch"], state["batch_index"], state["step"], state["elapsed"]
        logging.info(f"Resumed training at epoch {epoch}, batch {batch_index} (step {step}, {elapsed / 3600:.2f} hours in).")

    def save_state():
        save_training_state(state_path, {
            "model": core.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "batch_index": batch_index, "step": step, "elapsed": elapsed,
        })

    max_time = args.hours * 3600 if args.hours is not None else float("inf")
    session_start = time.perf_counter() - elapsed
    last_checkpoint = time.perf_counter()
    stopped_by_time = False
    generator = torch.Generator()
    logging.info(f"{steps_per_epoch} batches per epoch, {total_steps} steps in total.")

    while epoch < args.epochs and not stopped_by_time:
        # the epoch's order depends only on (seed, epoch), so a resumed run replays the same batches
        order, batches = length_batches(train_data["lengths"], args.batch_size, generator.manual_seed(args.seed + epoch))
        order = order.to(device)
        totals, words, interval_start = None, 0, time.perf_counter()
        core.train()
        while batch_index < len(batches):
            start, end, length = batches[batch_index]
            inputs, targets, step_mask = batch_tensors(train_data, order[start:end], length)
            lr = learning_rate(step, total_steps)
            focus_coef = focus_coefficient(step, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            with autocast():
                logits, focus_entropy, _ = model(inputs, hard=False)
            loss, batch_totals = core.loss_from_outputs(logits, focus_entropy, targets, step_mask, focus_coef, IGNORE_INDEX)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # hardening reads switch items in and out abruptly; clipping keeps those steps from derailing the fit
            torch.nn.utils.clip_grad_norm_(core.parameters(), args.grad_clip)
            optimizer.step()

            # summed on the device; read back only when logging
            totals = batch_totals if totals is None else {k: totals[k] + v for k, v in batch_totals.items()}
            words += end - start
            step += 1
            batch_index += 1
            elapsed = time.perf_counter() - session_start

            last_batch = batch_index == len(batches)
            if step % args.log_every == 0 or last_batch:
                stats = Word_87_Core.summarize(totals)
                speed = words / max(time.perf_counter() - interval_start, 1e-6)
                logging.info(f"epoch {epoch} step {step}/{total_steps} | lr {lr:.2e} focus {focus_coef:.3g} | "
                             f"ce {stats['ce']:.4f} entropy {stats['focus_entropy']:.4f} acc {stats['accuracy']:.4f} "
                             f"success {stats['success']:.4f} | {speed:.0f} words/s")
                monitor = None
                if last_batch:
                    monitor = evaluate(monitor_data, hard=True, batch_size=args.eval_batch_size,
                                       max_per_length=args.monitor_size, seed=args.seed)["overall"]
                    logging.info(f"epoch {epoch} done | monitor (test sample, hard) acc {monitor['accuracy']:.4f} "
                                 f"success {monitor['success']:.4f}")
                    core.train()
                recorder.record([step, epoch, lr, focus_coef, stats["ce"], stats["focus_entropy"], stats["accuracy"],
                                 stats["success"], monitor and monitor["accuracy"], monitor and monitor["success"], speed])
                recorder.write()
                totals, words, interval_start = None, 0, time.perf_counter()

            if elapsed > max_time:
                stopped_by_time = True
                logging.info(f"--hours reached after {step} steps, stopping training.")
                break
            if time.perf_counter() - last_checkpoint > args.checkpoint_minutes * 60:
                save_state()
                last_checkpoint = time.perf_counter()

        if batch_index == len(batches):
            epoch += 1
            batch_index = 0
        save_state()
        last_checkpoint = time.perf_counter()

    # the final weights mark the experiment as trained; the resume state is no longer needed
    core.save(num_to_keep=1)
    info = {"steps": step, "epochs_completed": epoch, "hours": elapsed / 3600, "stopped_by_time": stopped_by_time,
            "total_steps_planned": total_steps}
    with open(os.path.join(experiment_path, TRAINING_INFO), "w") as f:
        json.dump(info, f, indent=2)
    if os.path.exists(state_path):
        os.remove(state_path)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reset",              "-r",   action="store_true", help="Delete the experiment (weights, logs, report) and train again.")
    parser.add_argument("--task",               "-t",   type=str, default="tagging", choices=["tagging", "identity"],
                        help="tagging: Merrill et al.'s prefix products, graded at every step; "
                             "identity: PaTH's A5 identity check, graded at the word's end. Default is 'tagging'.")
    parser.add_argument("--group",              "-g",   type=str, default="A5", help="Group of the tagging task, upstream naming. Default is 'A5'.")
    parser.add_argument("--length",             "-k",   type=int, default=10, help="Longest word length k; train mixes 2..k, test is unseen length-k words. Default is 10.")
    parser.add_argument("--generate",                   action="store_true", help="Tagging: sample words instead of reading upstream's csv files.")
    parser.add_argument("--num-samples",                type=int, default=100000, help="Words per length when sampling. Default is 100000.")
    parser.add_argument("--max-samples",                type=int, default=None, help="Cap on the words read per upstream file. Default is all.")
    parser.add_argument("--train-size",                 type=float, default=0.8, help="Fraction of the length-k words in train. Default is 0.8.")
    parser.add_argument("--scale",              "-s",   type=str, default="medium", choices=["small", "medium", "large"], help="The scale of the network. Default is 'medium'.")
    parser.add_argument("--cell",               "-cell", type=str, default="gru", choices=["lstm", "gru", "residual"], help="Recurrent cell. Default is 'gru'.")
    parser.add_argument("--bandwidth",          "-n",   type=int, default=4, help="Items each head reads per step (N). Default is 4.")
    parser.add_argument("--heads",                      type=int, default=1, help="Attention heads, each with its own bandwidth. Default is 1.")
    parser.add_argument("--steps-per-token",    "-spt", type=float, default=1, help="Recurrent steps per token r: a length-L word runs ceil(r * L) steps, "
                                                        "its token i answered at step ceil((i + 1) * S / L) - 1. At least 1. Default is 1.")
    parser.add_argument("--focus-coef",                 type=float, default=0.1, help="Weight of the focus entropy penalty. Default is 0.1.")
    parser.add_argument("--focus-warmup",               type=float, default=0.25, help="Fraction of training over which the focus penalty ramps up from 0. Default is 0.25.")
    parser.add_argument("--epochs",             "-e",   type=int, default=20, help="Training epochs. Default is 20.")
    parser.add_argument("--hours",              "-hr",  type=float, default=None, help="Stop training after this many hours (counted across resumes). Default is no limit.")
    parser.add_argument("--batch-size",         "-b",   type=int, default=1024, help="Training batch size. Default is 1024.")
    parser.add_argument("--eval-batch-size",            type=int, default=8192, help="Evaluation batch size. Default is 8192.")
    parser.add_argument("--lr",                         type=float, default=1e-3, help="Peak learning rate. Default is 1e-3.")
    parser.add_argument("--min-lr-ratio",               type=float, default=0.1, help="Final learning rate, as a fraction of --lr (cosine decay). Default is 0.1.")
    parser.add_argument("--warmup-steps",               type=int, default=1000, help="Linear learning rate warmup steps. Default is 1000.")
    parser.add_argument("--weight-decay",               type=float, default=0.01, help="AdamW weight decay. Default is 0.01.")
    parser.add_argument("--grad-clip",                  type=float, default=1.0, help="Gradient norm clip. Default is 1.0.")
    parser.add_argument("--amp",                        type=str, default="auto", choices=["auto", "bf16", "fp32"],
                        help="auto: bf16 autocast where the GPU supports it, else fp32. Default is 'auto'.")
    parser.add_argument("--compile",                    action="store_true", help="torch.compile the core (a graph per word length and batch shape; slow first steps).")
    parser.add_argument("--log-every",                  type=int, default=200, help="Steps between training logs. Default is 200.")
    parser.add_argument("--checkpoint-minutes",         type=float, default=15, help="Minutes between resume checkpoints. Default is 15.")
    parser.add_argument("--monitor-size",               type=int, default=20000, help="Test words evaluated after every epoch for the training log. Default is 20000.")
    parser.add_argument("--train-eval-size",            type=int, default=20000, help="Train words per length evaluated for the report. Default is 20000.")
    parser.add_argument("--seed",                       type=int, default=20261217)
    args = parser.parse_args()

    if args.length < 2:
        parser.error("--length must be at least 2")
    if args.steps_per_token < 1:
        parser.error("--steps-per-token must be at least 1")
    if args.task == "identity" and args.group != "A5":
        parser.error("the identity task is PaTH's A5 task; --group applies to the tagging task only")

    experiment_path = (f"{APP_ROOT}/experiments/word_87_{args.task}_{args.group}_k_{args.length}"
                       f"{'_generated' if args.generate else ''}_n_{args.bandwidth}_h_{args.heads}_r_{args.steps_per_token:g}"
                       f"_size_{args.scale}_cell_{args.cell}_a")
    parameters_path = f"{experiment_path}/parameters"
    if args.reset and os.path.exists(experiment_path):
        shutil.rmtree(experiment_path)
    os.makedirs(parameters_path, exist_ok=True)

    logging.basicConfig(level=logging.INFO, handlers=[
        logging.StreamHandler(), logging.FileHandler(os.path.join(experiment_path, "run.log")),
    ])
    logging.info("With arguments:")
    for arg in vars(args):
        value = getattr(args, arg)
        if value != parser.get_default(arg):
            logging.info(f"  --{arg}: {value} (default: {parser.get_default(arg)})")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")  # TF32 for the fp32 parts
    if args.amp == "fp32" or device.type != "cuda":
        amp_dtype = None
    elif args.amp == "bf16" or torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    else:
        logging.info("bf16 is not supported on this GPU; training in fp32.")
        amp_dtype = None
    logging.info(f"Device {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "")
                 + f", autocast {amp_dtype}")

    train_split, test_split, meta = load_dataset(
        args.task, args.group, args.length, train_size=args.train_size, generate=args.generate,
        num_samples=args.num_samples, max_samples=args.max_samples, seed=args.seed,
    )
    logging.info(f"Dataset: {meta['num_train']} train, {meta['num_test']} test words; train lengths {meta['train_lengths']}.")
    train_data, test_data = to_device(train_split), to_device(test_split)

    if args.scale == "small":
        hidden_size, node_dim, layers = 128, 64, [1, 1]
    elif args.scale == "medium":
        hidden_size, node_dim, layers = 256, 256, [1, 1, 1]
    else:
        hidden_size, node_dim, layers = 256, 256, [1, 1, 1, 1]

    checkpoint = latest_checkpoint(parameters_path)
    core = Word_87_Core(
        num_tokens=meta["num_tokens"], num_classes=meta["num_classes"],
        max_len=args.length,
        node_dim=node_dim,
        hidden_size=hidden_size, layers=layers,
        bandwidth=args.bandwidth, num_heads=args.heads,
        steps_per_token=args.steps_per_token,
        pad_token_id=TOKEN_PAD,
        cell=args.cell,
        device=device, persistence_path=parameters_path,
    ).to(device)
    if args.compile:
        # graphs specialize on the word length (the recurrence unrolls over it), the batch shape and train / eval mode
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        model = torch.compile(core)
    else:
        model = core
    parameter_count = sum(p.numel() for p in core.parameters())
    logging.info(f"Word_87_Core with {parameter_count:,} parameters.")

    info_path = os.path.join(experiment_path, TRAINING_INFO)
    if checkpoint is not None:
        # Safe_nn_Module.load falls back to fresh weights on a mismatch; reload strictly so that cannot pass silently
        core.load_state_dict(torch.load(checkpoint, map_location=device)["model_state_dict"])
        logging.info(f"Found trained weights {checkpoint}; skipping training (--reset to retrain).")
        training_info = {}
        if os.path.exists(info_path):
            with open(info_path) as f:
                training_info = json.load(f)
    else:
        training_info = train(train_data, test_data, experiment_path)

    logging.info("Evaluating the test set.")
    test_length = int(test_data["lengths"].max())  # every test word has length k
    test_hard = evaluate(test_data, hard=True, batch_size=args.eval_batch_size, collect_reads=True)
    test_soft = evaluate(test_data, hard=False, batch_size=args.eval_batch_size)
    logging.info("Evaluating a train sample per length.")
    train_hard = evaluate(train_data, hard=True, batch_size=args.eval_batch_size,
                          max_per_length=args.train_eval_size, seed=args.seed)
    for name, result in (("test hard", test_hard), ("test soft", test_soft), ("train hard", train_hard)):
        stats = result["overall"]
        logging.info(f"{name}: accuracy {stats['accuracy']:.4f} success {stats['success']:.4f} ce {stats['ce']:.4f}")

    report = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": vars(args),
        "dataset": {key: meta[key] for key in ("num_train", "num_test", "train_lengths", "missing_lengths", "source",
                                               "num_tokens", "num_classes")},
        "model": {"parameters": parameter_count, "hidden_size": hidden_size, "node_dim": node_dim, "layers": layers},
        "training": training_info,
        "test": {"hard": {"overall": test_hard["overall"]}, "soft": {"overall": test_soft["overall"]}},
        "train": {"hard": {key: train_hard[key] for key in ("overall", "per_length")}},
        "read_patterns": read_patterns(test_hard["reads"], test_hard["reached"], core.answer_steps(
            torch.tensor([test_length]), test_length)[0].tolist()),
    }
    write_report(experiment_path, report)
    logging.info(f"Report written to {experiment_path}/report.md")
