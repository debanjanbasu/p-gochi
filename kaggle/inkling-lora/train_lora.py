"""Train a system-1 LoRA adapter for the compressed Inkling-2-Mini artifact.

The adapter targets the **dense attention projections** of the text model —
the modules the Rust engine's `LoraSlot` mapping understands.  MoE experts
stay frozen at their source quantization (they dominate the parameter count
and are not LoRA targets here).

Output format is the `gochi-lora-v1` contract consumed by
`gochi-engine/src/lora.rs`:

  <out>/adapter.json         manifest (format, base_model, alpha, r, targets[])
  <out>/adapter.safetensors  F32 tensors `lora.<module>.lora_a` [rank, in]
                             and `lora.<module>.lora_b` [out, rank]

Manifest `targets[].tensor` uses **source-model** names
(`model.llm.layers.<L>.attn.wq_du.weight`), which the engine maps to its
slots; safetensors keys use `lora.*` to avoid colliding with the base model.

HF module path -> source tensor name mapping (transformers 5.24 Inkling2Loop):
  layers.<L>.self_attn.q_proj.linear   -> model.llm.layers.<L>.attn.wq_du.weight
  layers.<L>.self_attn.k_proj.linear   -> model.llm.layers.<L>.attn.wk_dv.weight
  layers.<L>.self_attn.v_proj.linear   -> model.llm.layers.<L>.attn.wv_dv.weight
  layers.<L>.self_attn.o_proj.linear   -> model.llm.layers.<L>.attn.wo_ud.weight
  layers.<L>.self_attn.o_proj.gate_proj-> model.llm.layers.<L>.attn.gate_attn.weight
  layers.<L>.self_attn.relative_position_bias.linear -> ...attn.wr_du.weight
  layers.<L>.mlp.gate.linear           -> model.llm.layers.<L>.mlp.gate.weight

Usage:
    python train_lora.py --model /tmp/inkling_probe_src --out /tmp/lora_out \
        --rank 16 --alpha 32 --max-steps 300 --seq-len 512 --corpus jev
    python train_lora.py --dry-run   # local validation: 8 examples, 1 fwd+bwd
"""
from __future__ import annotations

import argparse
import json
import random
import time

import torch
from safetensors.torch import save_file

ADAPTER_FORMAT = "gochi-lora-v1"

# hf module suffix (relative to layers.<L>.) -> source tensor suffix
# Each entry: (hf_suffix, source_suffix)
TARGET_MAP = [
    ("self_attn.q_proj.linear", "attn.wq_du.weight"),
    ("self_attn.k_proj.linear", "attn.wk_dv.weight"),
    ("self_attn.v_proj.linear", "attn.wv_dv.weight"),
    ("self_attn.o_proj.linear", "attn.wo_ud.weight"),
    ("self_attn.o_proj.gate_proj", "attn.gate_attn.weight"),
    ("self_attn.relative_position_bias.linear", "attn.wr_du.weight"),
    ("mlp.gate.linear", "mlp.gate.weight"),
]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

# ---------------------------------------------------------------------------
# SYSTEM-1 (jev) prompt template — canonical.  Must stay byte-identical to
# kaggle/inkling-lora/systemone_template.txt, which gochi-engine's
# examples/serve.rs (POST /v1/systemone) adopts verbatim.  Tokenization uses
# add_special_tokens=False; tok(prompt)+tok(target) == tok(prompt+target)
# holds for this shape (verified on the Inkling-2-Mini tokenizer), so the
# label mask is exact.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are system-1, a fast decision engine. Given a state and a set of "
    "questions, answer every question as a single JSON object and nothing else."
)

SYSTEMONE_TEMPLATE = (
    "<|message_system|><|content_text|>" + SYSTEM_PROMPT + "<|end_message|>\n"
    "<|message_user|><|content_text|>STATE:\n{state}\n\n"
    "QUESTIONS:\n{questions_json}\n\n"
    "Answer with a single JSON object.<|end_message|>\n"
    "<|message_model|><|content_text|>"
)

# ---------------------------------------------------------------------------
# Synthetic jev corpus.  Ticket-style state paragraphs + 2-4 questions per
# example, each noul/choice/score, with a programmatically-built target JSON
# matching the /v1/systemone response contract.
# ---------------------------------------------------------------------------
_STATE_TEMPLATES = [
    "Ticket #{tid}\nCustomer: {name} ({email})\nPlan: {plan}\nIssue: {issue}\nHistory: {history}",
    "Ticket #{tid}\nAccount: {name} <{email}>\nSubscription: {plan} since {since}\nComplaint: {issue}\nPrevious contacts: {history}",
    "Order #{tid}\nCustomer {name} ({email})\nItems: {issue}\nStatus: {history}\nNotes: {plan}",
]
_ISSUES = [
    "charged twice for the monthly subscription",
    "never received the refund promised 10 days ago",
    "package marked delivered but nothing arrived",
    "asking for a dark mode in the mobile app",
    "API rate limit too low for our usage",
    "cannot log in after password reset",
    "invoice shows wrong billing address",
    "asking for an export of all account data",
    "shipping cost doubled at checkout",
    "app crashes when uploading large files",
]
_PLANS = ["free", "pro", "team", "enterprise"]
_HISTORIES = [
    "opened 2 earlier tickets, both resolved",
    "first contact",
    "escalated once before, unresolved",
    "VIP customer since 2021",
    "3 open tickets",
]
_NAMES = ["Ana Petrov", "Jon Smith", "Mei Chen", "Ravi Kumar", "Lucia Gomez", "Tom Becker",
          "Sara Ali", "Dan Novak", "Ivy Zhang", "Omar Farouk"]
_EMAILS = ["ana.petrov@example.com", "jon.smith@example.com", "mei.chen@example.com",
           "ravi.kumar@example.com", "lucia.gomez@example.com", "tom.becker@example.com",
           "sara.ali@example.com", "dan.novak@example.com", "ivy.zhang@example.com",
           "omar.farouk@example.com"]

_NOUL_INSTRUCTIONS = [
    "Should this ticket be escalated to a human agent?",
    "Is the customer eligible for an automatic refund?",
    "Does this state contain a security risk?",
    "Should we offer a discount on the next invoice?",
]
_NOUL_CRITERIA = [
    "Escalate if money is owed, the customer is angry, or the issue is unresolved after 7 days.",
    "Refund if the charge is a duplicate or the service was not delivered.",
    "Security risk if credentials, payment data, or account access are mentioned.",
    "Discount if the customer is on a paid plan and has had 2+ issues this quarter.",
]


_CHOICE_SETS = [
    ("priority", ["low", "medium", "high", "urgent"],
     "Pick the ticket priority.",
     "urgent = security risk or money owed > $100; high = unresolved > 7 days; medium = single issue; low = feature request."),
    ("category", ["billing", "shipping", "bug", "feature_request", "account"],
     "Classify the ticket category.",
     "billing = payment/invoice/refund; shipping = delivery; bug = crash/error; feature_request = new capability; account = login/access."),
    ("sentiment", ["angry", "neutral", "happy"],
     "Rate the customer sentiment.",
     "angry = ALL CAPS, exclamation marks, or words like furious/terrible; happy = thanks/praise; else neutral."),
    ("next_action", ["refund", "reply", "escalate", "close"],
     "Choose the best next action.",
     "refund = money owed; escalate = security/legal; close = resolved/feature request; else reply."),
]
_SCORE_SETS = [
    ("satisfaction", {"1": "angry", "2": "dissatisfied", "3": "neutral", "4": "satisfied", "5": "delighted"},
     "Score the customer satisfaction from 1 to 5.",
     "5 = delighted/thankful, 1 = furious/demanding refund, else in between."),
    ("churn_risk", {"1": "none", "2": "low", "3": "medium", "4": "high", "5": "certain"},
     "Score the churn risk from 1 to 5.",
     "5 = explicit cancellation threat, 1 = loyal long-term customer with a small issue."),
    ("urgency", {"1": "can wait", "2": "this week", "3": "today", "4": "within hours", "5": "immediately"},
     "Score the urgency from 1 to 5.",
     "5 = security incident or large money at stake now; 1 = cosmetic question."),
]


def _round2(x: float) -> float:
    return round(x + 1e-9, 2)


def _sample_noul(rng: random.Random) -> float:
    r = rng.random()
    if r < 0.4:
        return 0.97 if rng.random() < 0.5 else 0.03
    if r < 0.7:
        return 0.5
    return _round2(rng.uniform(0.05, 0.95))


def _sample_choice_probs(rng: random.Random, labels: list[str]) -> dict[str, float]:
    raw = [rng.uniform(0.2, 1.0) for _ in labels]
    if rng.random() < 0.4:  # make one clearly dominant
        raw[rng.randrange(len(labels))] *= 8.0
    tot = sum(raw)
    probs = [_round2(x / tot) for x in raw]
    # fix rounding drift on the last label
    probs[-1] = _round2(1.0 - sum(probs[:-1]))
    return dict(zip(labels, probs))


def _confidence(probs: list[float]) -> float:
    return _round2(max(probs))


def _build_question(rng: random.Random, qtype: str) -> tuple[dict, dict]:
    """Return (question_spec, answer_object) for one question."""
    if qtype == "noul":
        p = _sample_noul(rng)
        q = {"type": "noul",
             "instructions": rng.choice(_NOUL_INSTRUCTIONS),
             "criteria": rng.choice(_NOUL_CRITERIA)}
        a = {"type": "noul", "noul": p,
             "probabilities": {"yes": p, "no": _round2(1.0 - p)},
             "confidence": _confidence([p, _round2(1.0 - p)])}
        return q, a
    if qtype == "choice":
        _, labels, instructions, criteria = rng.choice(_CHOICE_SETS)
        probs = _sample_choice_probs(rng, labels)
        q = {"type": "choice",
             "instructions": instructions + f" One of: {', '.join(labels)}.",
             "criteria": criteria}
        a = {"type": "choice", "choice": max(probs, key=probs.get),
             "probabilities": probs, "confidence": _confidence(list(probs.values()))}
        return q, a
    # score
    _, legend, instructions, criteria = rng.choice(_SCORE_SETS)
    x = rng.choice([1, 2, 3, 4, 5])
    q = {"type": "score", "instructions": instructions, "criteria": criteria}
    a = {"type": "score", "score": x, "legend": legend,
         "confidence": _round2(rng.uniform(0.6, 0.99))}
    return q, a


def _sample_state(rng: random.Random) -> str:
    tpl = rng.choice(_STATE_TEMPLATES)
    return tpl.format(
        tid=rng.randint(1000, 99999),
        name=rng.choice(_NAMES),
        email=rng.choice(_EMAILS),
        plan=rng.choice(_PLANS),
        issue=rng.choice(_ISSUES),
        history=rng.choice(_HISTORIES),
        since=rng.choice(["2021", "2022", "2023", "2024", "2025"]),
    )


def _sample_questions(rng: random.Random) -> tuple[dict, dict]:
    n = rng.randint(2, 4)
    types = rng.sample(["noul", "choice", "score"], k=min(n, 3))
    while len(types) < n:
        types.append(rng.choice(["noul", "choice", "score"]))
    names = ["q1", "q2", "q3", "q4"]
    questions: dict[str, dict] = {}
    answers: dict[str, dict] = {}
    for i, qt in enumerate(types):
        q, a = _build_question(rng, qt)
        questions[names[i]] = q
        answers[names[i]] = a
    return questions, answers


def render_jev_prompt(state: str, questions: dict) -> str:
    """Canonical /v1/systemone prompt (see systemone_template.txt).

    Question names are sorted so the prompt matches the server byte-for-byte:
    the Rust renderer (gochi-engine/src/jev.rs::render_prompt_parts) uses a
    BTreeMap, i.e. sorted names. Each question's own fields keep the trainer's
    order (type, instructions, criteria), which the server also reproduces.
    """
    ordered = {name: questions[name] for name in sorted(questions)}
    return SYSTEMONE_TEMPLATE.format(
        state=state,
        questions_json=json.dumps(ordered, separators=(", ", ": "), ensure_ascii=False),
    )


def render_jev_target(answers: dict) -> str:
    """Canonical /v1/systemone target: the JSON answer object + end token.

    Answers are sorted by question name, matching the prompt's order and the
    server's response ordering.
    """
    ordered = {name: answers[name] for name in sorted(answers)}
    return json.dumps({"answers": ordered}, separators=(", ", ": "), ensure_ascii=False) + "<|end_message|>"


def load_jev_corpus(tokenizer, num_examples: int, seq_len: int, seed: int = 1337):
    """Build (input_ids, labels) pairs; labels are -100 on the prompt part.

    Returns list of (ids: list[int], labels: list[int]) truncated to seq_len.
    """
    rng = random.Random(seed)
    out = []
    for _ in range(num_examples):
        state = _sample_state(rng)
        questions, answers = _sample_questions(rng)
        prompt = render_jev_prompt(state, questions)
        target = render_jev_target(answers)
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        target_ids = tokenizer(target, add_special_tokens=False).input_ids
        # Sanity: concatenation must tokenize identically to the joint string
        # (required for an exact label mask).
        joint = tokenizer(prompt + target, add_special_tokens=False).input_ids
        assert prompt_ids + target_ids == joint, "tokenizer not additive on jev sample"
        ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + target_ids
        if len(ids) > seq_len:
            ids = ids[:seq_len]
            labels = labels[:seq_len]
        out.append((ids, labels))
    return out

def load_corpus(name: str, tokenizer, max_samples: int, seq_len: int) -> list[torch.Tensor]:
    if name == "wikitext":
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        texts = [t for t in ds["text"] if len(t.strip()) > 50][: max_samples * 4]
    else:
        texts = [l.strip() for l in Path(name).read_text().splitlines() if len(l.strip()) > 50]
    blob = "\n\n".join(texts)
    ids = tokenizer(blob, return_tensors="pt").input_ids[0]
    blocks = []
    for i in range(0, len(ids) - seq_len, seq_len):
        blocks.append(ids[i : i + seq_len])
        if len(blocks) >= max_samples:
            break
    return blocks


def _tiny_random_inkling2_loop(vocab_size: int):
    """Construct a tiny random-weights Inkling2LoopForConditionalGeneration on CPU."""
    from transformers.models.inkling2_loop.configuration_inkling2_loop import (
        Inkling2LoopConfig,
        Inkling2LoopTextConfig,
    )
    from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForConditionalGeneration,
    )
    tc = Inkling2LoopTextConfig(
        num_hidden_layers=3, hidden_size=64, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=vocab_size,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
        sliding_window_size=16, layer_types=["full_attention", "full_attention", "full_attention"],
        conv_kernel_size=4, sconv_kernel_size=4, moe_intermediate_size=32,
        n_routed_experts=2, num_experts_per_tok=1,
        n_layers_per_attn_res_block=1, loop_layer_index_start=1, loop_layer_index_end=2,
        loop_num_passes=1, eos_token_id=vocab_size - 1, pad_token_id=0, bos_token_id=1,
    )
    vc = Inkling2VisionConfig(text_hidden_size=64, hidden_size=32, intermediate_size=64,
                               num_hidden_layers=1, num_attention_heads=2, patch_size=8,
                               num_channels=3, projection_hidden_dim=64)
    cfg = Inkling2LoopConfig(text_config=tc, vision_config=vc, eos_token_id=vocab_size - 1)
    with torch.device("meta"):
        m = Inkling2LoopForConditionalGeneration._from_config(cfg, dtype=torch.float32)
    m = m.to_empty(device="cpu")
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.02)
    return m


def dry_run() -> None:
    """--dry-run: build 8 jev examples, verify masking, one fwd+bwd on a tiny model."""
    from transformers import AutoTokenizer
    log("dry-run: loading tokenizer thinkingmachines/Inkling-2-Mini")
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    examples = load_jev_corpus(tok, num_examples=8, seq_len=1024)
    log(f"dry-run: built {len(examples)} examples")
    ids0, labels0 = examples[0]
    n_sup = sum(1 for x in labels0 if x != -100)
    assert n_sup > 0, "no supervised tokens in example 0"
    assert len(ids0) == len(labels0)
    # decode prompt and target of example 0 for eyeballing
    prompt = render_jev_prompt  # noqa: F841 (documentation anchor)
    rng = random.Random(1337)
    state = _sample_state(rng)
    questions, answers = _sample_questions(rng)
    p_str = render_jev_prompt(state, questions)
    t_str = render_jev_target(answers)
    print("=" * 70)
    print("EXAMPLE 0 PROMPT:")
    print(p_str)
    print("-" * 70)
    print("EXAMPLE 0 TARGET:")
    print(t_str)
    print("=" * 70)
    # verify mask alignment on every example
    for ids, labels in examples:
        n = sum(1 for x in labels if x != -100)
        assert n > 0
        assert all(labels[i] == -100 for i in range(len(ids) - n))
    # tiny model fwd+bwd on the full first example
    vocab = len(tok)
    log(f"dry-run: tiny random Inkling2Loop (vocab={vocab}) on cpu, one fwd+bwd")
    model = _tiny_random_inkling2_loop(vocab)
    ids = torch.tensor([ids0], dtype=torch.long)
    labels = torch.tensor([labels0], dtype=torch.long)
    out = model(input_ids=ids, labels=labels, use_cache=False)
    out.loss.backward()
    assert torch.isfinite(out.loss), f"loss not finite: {out.loss}"
    log(f"dry-run OK: loss={out.loss.item():.4f}, supervised tokens={n_sup}, seq={len(ids0)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/tmp/inkling_probe_src")
    ap.add_argument("--artifact", default="/tmp/v4_artifact/output")
    ap.add_argument("--out", default="/tmp/lora_out")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--corpus", default="jev")
    ap.add_argument("--max-samples", type=int, default=2048)
    ap.add_argument("--dry-run", action="store_true",
                    help="local validation: 8 examples, tokenize, one fwd+bwd on a tiny random model; no artifact needed")
    args = ap.parse_args()
    if args.dry_run:
        dry_run()
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForConditionalGeneration,
    )
    from peft import LoraConfig, get_peft_model, TaskType
    import v4_artifact

    artifact = args.artifact
    log(f"building HF skeleton from {artifact} and installing the v4 compressed weights")
    tok = AutoTokenizer.from_pretrained(artifact)
    cfg = AutoConfig.from_pretrained(artifact)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration._from_config(cfg, dtype=torch.bfloat16)
    # Best available accelerator, chosen BEFORE loading weights so dense
    # matrices install directly onto the GPU (CUDA > MPS > CPU).
    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    log(f"training device: {dev}")
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    # Install dense weights on CPU (avoids a transient full-stack allocation on
    # GPU 0), then shard layers across GPUs below.
    st = v4_artifact.load_dense_weights(model, artifact, device=None)
    # Spread layers across available GPUs: layers 0..n/2-1 on cuda:0, rest cuda:1.
    if n_gpu > 1:
        lm = model.model.language_model
        half = len(lm.layers) // 2
        for i, layer in enumerate(lm.layers):
            d = f"cuda:{0 if i < half else 1}"
            for p in layer.parameters(recurse=True):
                if not p.is_meta:
                    p.data = p.data.to(d)
            for b in layer.buffers(recurse=True):
                if not b.is_meta:
                    b.data = b.data.to(d)
    log(f"dense weights installed: {st}")
    se = v4_artifact.install_expert_decoders(model, artifact)
    log(f"expert decoders installed: {se}")
    # load_dense_weights replaces meta params with real tensors in-place,
    # so do NOT call to_empty() here (it would wipe them). Just cast dtype/device.
    v4_artifact.materialize_expert_placeholders(model)
    # Best available accelerator: CUDA (Kaggle T4/A100) > MPS (Apple Silicon) > CPU.
    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    log(f"training device: {dev}")
    # The vision tower stays on meta (text-only training); move only the text
    # stack + head so .to() never sees a meta tensor.
    v4_artifact.finalize_dtypes(model)
    n_layers = model.config.text_config.num_hidden_layers
    if args.layers == "all":
        layer_ids = list(range(n_layers))
    else:
        layer_ids = [int(x) for x in args.layers.split(",")]
    log(f"adapting layers: {layer_ids}")

    # PEFT target module *leaf* names.  PEFT matches by suffix, so use the
    # leaf `linear` / `gate_proj` of the projection wrappers.
    target_leaves = ["linear"]  # q/k/v/o projections (engine LoRA slots)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        target_modules=list(target_leaves),
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    # The artifact-loaded base weights must NOT require grad (frozen, quantized);
    # only the LoRA A/B matrices train. PEFT sets this, but enforce explicitly.
    for n, p in model.named_parameters():
        if "lora_" not in n:
            p.requires_grad_(False)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    # After PEFT wraps the model, move EVERY non-meta param/buffer to the
    # training device — this covers dense weights, message gates, verbatim
    # buffers, and the LoRA A/B params PEFT just created.  Meta expert
    # placeholders are skipped (never read by the patched forward).
    for n, p in model.named_parameters():
        if not p.is_meta:
            p.data = p.data.to(device=dev)
    for n, b in model.named_buffers():
        if not b.is_meta:
            b.data = b.data.to(device=dev)

    if args.corpus == "jev":
        pairs = load_jev_corpus(tok, args.max_samples, args.seq_len)
        log(f"corpus: {len(pairs)} jev examples (prompt masked, target supervised)")
    else:
        pairs = [(blk.tolist(), blk.tolist()) for blk in
                 load_corpus(args.corpus, tok, args.max_samples, args.seq_len)]
        log(f"corpus: {len(pairs)} blocks of {args.seq_len} tokens")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()
    step = 0
    t0 = time.time()
    for ex_ids, ex_labels in pairs:
        if step >= args.max_steps:
            break
        ids = torch.tensor([ex_ids], dtype=torch.long, device=dev)
        labels = torch.tensor([ex_labels], dtype=torch.long, device=dev)
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        step += 1
        if step % 10 == 0:
            log(f"step {step}/{args.max_steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
    log(f"training done after {step} steps")

    # ---- export in gochi-lora-v1 format -----------------------------------
    # peft >= 0.14 removed PeftModel.get_peft_model_state_dict; the
    # module-level helper is the stable entry point (and falls back fine on
    # older versions).
    from peft.utils.save_and_load import get_peft_model_state_dict
    state = get_peft_model_state_dict(model)
    # state keys look like: base_model.model.model.llm.layers.6.self_attn.q_proj.linear.lora_A.weight
    tensors: dict[str, torch.Tensor] = {}
    targets: list[dict] = []
    for key, t in state.items():
        m = key
        for pre in ("base_model.model.", "base_model."):
            if m.startswith(pre):
                m = m[len(pre):]
                break
        assert m.endswith(".lora_A.weight") or m.endswith(".lora_B.weight"), m
        kind = "lora_a" if m.endswith("lora_A.weight") else "lora_b"
        module = m[: -len(".lora_A.weight")]
        # module like: model.llm.layers.6.self_attn.q_proj.linear
        mm = re_match = module
        layer = None
        if "layers." in mm:
            layer = int(mm.split("layers.", 1)[1].split(".", 1)[0])
        if layer is not None and layer not in layer_ids:
            continue
        # map hf module -> source tensor
        rel = mm.split("layers.", 1)[1] if "layers." in mm else ""
        rel = rel.split(".", 1)[1] if "." in rel else rel  # drop layer id
        src_suffix = None
        for hf_suf, src_suf in TARGET_MAP:
            if rel == hf_suf or rel.endswith("." + hf_suf):
                src_suffix = src_suf
                break
        if src_suffix is None:
            continue
        src_tensor = f"model.llm.layers.{layer}.{src_suffix}"
        safe = "lora." + module.replace(".", "_") + f".{kind}"
        tensors[safe] = t.detach().to(torch.float32).contiguous()
        targets.append((src_tensor, kind, safe, t.shape))
    # pair a/b per source tensor
    by_src: dict[str, dict] = {}
    for src_tensor, kind, safe, shape in targets:
        e = by_src.setdefault(src_tensor, {"tensor": src_tensor, "alpha": args.alpha})
        if kind == "lora_a":
            e["rank"], e["in_features"] = int(shape[0]), int(shape[1])
            e["lora_a"] = safe
        else:
            e["out_features"], e["rank_b"] = int(shape[0]), int(shape[1])
            e["lora_b"] = safe
    manifest_targets = []
    for src_tensor, e in sorted(by_src.items()):
        rank = e.get("rank", e.get("rank_b"))
        manifest_targets.append({
            "tensor": src_tensor,
            "rank": int(rank),
            "alpha": float(args.alpha),
            "lora_a": e["lora_a"],
            "lora_b": e["lora_b"],
        })
    manifest = {
        "format": ADAPTER_FORMAT,
        "base_model": "thinkingmachines/Inkling-2-Mini (v4 compressed artifact)",
        "alpha": float(args.alpha),
        "r": int(args.rank),
        "targets": manifest_targets,
    }
    keep = {t["lora_a"] for t in manifest_targets} | {t["lora_b"] for t in manifest_targets}
    (out / "adapter.json").write_text(json.dumps(manifest, indent=1))
    save_file({k: v for k, v in tensors.items() if k in keep}, str(out / "adapter.safetensors"))
    nbytes = sum(v.numel() * 4 for k, v in tensors.items() if k in keep)
    log(f"wrote {out}/adapter.json ({len(manifest_targets)} targets) "
        f"and adapter.safetensors ({nbytes / 1e6:.1f} MB f32)")


if __name__ == "__main__":
    main()
