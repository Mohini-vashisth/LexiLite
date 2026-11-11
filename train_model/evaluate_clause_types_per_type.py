#!/usr/bin/env python3
"""
Per-type choice between the two detectors, made on TRAINING contracts only.

For each of the eight types we pick one of:
  embeddings alone   (cutoff tuned on training contracts; nothing is sent anywhere)
  filter + LLM       (embeddings flag at a low cutoff, a few-shot LLM confirms)

Rule, fixed before any run ("recall first, keep embeddings if it's close"):
  on 300 training chunks per type (150 real positives + 150 other chunks, seed 13,
  never the chunks used as few-shot examples), compare RECALL on the positives.
  Filter + LLM wins the type only if its recall beats the embeddings' by more than
  CLOSE_MARGIN; otherwise the embeddings are kept.
Every chunk's embedding score comes from a model that never saw its contract
(out-of-fold), so the choice never touches the test contracts.

Then --phase final runs the chosen mix once on the held-out sample and checks the
same win rule as before (recall >= 0.80 on 5 of 8 types, macro F1 >= 0.50, under
25% of chunks sent to the LLM). The rule is unchanged.

Usage (from the repo root; needs evaluate_clause_types.py's output first, and a
local model server such as Ollama reachable through --api-url):
    python3 train_model/evaluate_clause_types_per_type.py --phase select --api-url http://localhost:11434/v1/chat/completions --model gpt-oss:20b
    python3 train_model/evaluate_clause_types_per_type.py --phase final  --api-url http://localhost:11434/v1/chat/completions --model gpt-oss:20b
Answers are cached, so an interrupted run resumes.
"""
import argparse
import concurrent.futures
import importlib.util
import json
import os
import random
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GENERATED_DIR = os.path.join(HERE, "data", "generated")
DEFAULT_CACHE_DIR = "/private/tmp/lexilite-cache"

spec = importlib.util.spec_from_file_location("flt", os.path.join(HERE, "evaluate_clause_types_filter.py"))
flt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flt)
base, llm = flt.base, flt.llm

POSITIVES_PER_TYPE = 150
OTHERS_PER_TYPE = 150
CLOSE_MARGIN = 0.05
SAMPLE_SEED = 13


def pick_method(embed_recall, llm_recall, margin=CLOSE_MARGIN):
    """'llm' only if its recall beats the embeddings' by more than the margin."""
    return "llm" if llm_recall - embed_recall > margin else "embeddings"


def sample_for_type(train_rows, type_name, exclude_texts, seed=SAMPLE_SEED,
                    positives=POSITIVES_PER_TYPE, others=OTHERS_PER_TYPE):
    """Indices into train_rows: up to `positives` real positives and `others` chunks
    without the type, skipping any chunk whose text is a few-shot example."""
    rng = random.Random(f"{seed}:{type_name}")
    usable = [i for i, r in enumerate(train_rows) if r["text"] not in exclude_texts]
    pos = [i for i in usable if type_name in train_rows[i]["types"]]
    neg = [i for i in usable if type_name not in train_rows[i]["types"]]
    return sorted(rng.sample(pos, min(positives, len(pos))) + rng.sample(neg, min(others, len(neg))))


def example_texts(examples):
    texts = set()
    for e in examples.values():
        texts.update(e["positives"])
        texts.add(e["near_miss"])
    return texts


def load_answers(path):
    answers = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            answers[row["id"]] = row["types"]
    return answers


def ask_all(todo, candidates, examples, answers, path, args, key):
    """Run the LLM on the chunks in `todo` ((id, text) pairs); cache each answer."""
    print(f"  {len(answers)} answered, {len(todo)} to ask")
    started, failed = time.time(), 0
    with open(path, "a", encoding="utf-8") as out, \
            concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(flt.confirm, text, candidates[cid], examples, key, args.model, 6, args.api_url): cid
                   for cid, text in todo}
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            cid = futures[future]
            types = future.result()
            if types is None:
                failed += 1
                continue
            answers[cid] = types
            out.write(json.dumps({"id": cid, "types": types}) + "\n")
            out.flush()
            if done % 50 == 0:
                print(f"  {done}/{len(todo)} answered, {time.time() - started:.0f}s", flush=True)
    print(f"  done: {failed} failed")


def select_phase(train, oof, cutoffs, tuned, examples, args, key, model_slug):
    texts = example_texts(examples)
    chosen_rows = {}
    for t in base.TYPES:
        for i in sample_for_type(train, t, texts):
            chosen_rows[i] = train[i]
    candidates = {flt.chunk_id(train[i]): [t for t in base.TYPES if oof[t][i] >= cutoffs[t]] for i in chosen_rows}
    flagged = [(flt.chunk_id(train[i]), train[i]["text"]) for i in chosen_rows if candidates[flt.chunk_id(train[i])]]
    print(f"{len(chosen_rows)} training chunks in the selection sample, stage 1 flags {len(flagged)}")

    path = os.path.join(args.out_dir, f"select_B_{model_slug}.jsonl")
    answers = load_answers(path)
    todo = [(cid, text) for cid, text in flagged if cid not in answers]
    if todo and not args.score_only:
        ask_all(todo, candidates, examples, answers, path, args, key)

    selection, lines = {}, []
    lines.append(f"{'type':34} {'positives':>9} {'embed recall':>12} {'LLM recall':>10} {'missing':>7}  choice")
    for t in base.TYPES:
        idx = [i for i in sample_for_type(train, t, texts) if t in train[i]["types"]]
        embed_recall = float(np.mean([oof[t][i] >= tuned[t] for i in idx]))
        got = [flt.chunk_id(train[i]) for i in idx]
        missing = sum(1 for cid in got if candidates[cid] and cid not in answers)
        llm_recall = float(np.mean([t in answers.get(cid, []) for cid in got]))
        choice = pick_method(embed_recall, llm_recall)
        selection[t] = choice
        lines.append(f"{t:34} {len(idx):>9} {embed_recall:>12.2f} {llm_recall:>10.2f} {missing:>7}  {choice}")
    report = ("PER-TYPE CHOICE, made on training chunks only "
              f"(filter + LLM must beat embeddings' recall by more than {CLOSE_MARGIN})\n" + "\n".join(lines))
    print("\n" + report)
    with open(os.path.join(args.out_dir, "per_type_selection.json"), "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2)
    with open(os.path.join(args.out_dir, "eval_report_per_type_selection.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")


def final_phase(test, sample, probs, cutoffs, tuned, examples, args, key, model_slug):
    path_sel = os.path.join(args.out_dir, "per_type_selection.json")
    selection = json.load(open(path_sel, encoding="utf-8"))
    llm_types = [t for t in base.TYPES if selection[t] == "llm"]
    print("filter + LLM for:", llm_types or "none", "| embeddings alone for:", [t for t in base.TYPES if t not in llm_types])
    ids = [flt.chunk_id(r) for r in sample]
    candidates = {cid: [t for t in llm_types if probs[t][i] >= cutoffs[t]] for i, cid in enumerate(ids)}
    flagged = [(cid, r["text"]) for cid, r in zip(ids, sample) if candidates[cid]]
    path = os.path.join(args.out_dir, f"final_B_{model_slug}.jsonl")
    answers = load_answers(path)
    todo = [(cid, text) for cid, text in flagged if cid not in answers]
    if todo and not args.score_only:
        ask_all(todo, candidates, examples, answers, path, args, key)
    unanswered = sum(1 for cid, _ in flagged if cid not in answers)

    predicted = []
    for i, cid in enumerate(ids):
        keep = {t for t in base.TYPES if selection[t] == "embeddings" and probs[t][i] >= tuned[t]}
        keep |= set(answers.get(cid, []))
        predicted.append(keep)
    weights = base.sample_weights(sample, test)
    columns = {"keywords": [base.keyword_predict(r["text"]) for r in sample],
               "embed (tuned)": [{t for t in base.TYPES if probs[t][i] >= tuned[t]} for i in range(len(sample))],
               "per-type mix": predicted}
    scores = {name: base.score(sample, pred, weights=weights) for name, pred in columns.items()}
    share = flt.share_sent(sample, weights, candidates, len(test))
    title = f"SAME {len(sample)} CHUNKS, reweighted to the full test set"
    report = [base.format_table(title, scores), "",
              f"the mix sends about {share:.1%} of all test chunks to the LLM",
              f"\nWIN RULE for the per-type mix" + ("" if not unanswered else f"  [PARTIAL: {unanswered} unanswered]")]
    for rule, (ok, value) in flt.check_win_rule(scores["per-type mix"], share).items():
        report.append(f"  {'PASS' if ok else 'fail'}  {rule}: {value}")
    text = "\n".join(report)
    print("\n" + text)
    with open(os.path.join(args.out_dir, "eval_report_per_type_final.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=["select", "final"], required=True)
    parser.add_argument("--model", default=llm.DEFAULT_MODEL)
    parser.add_argument("--api-url", default=llm.GROQ_API_URL)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--score-only", action="store_true", help="do not call the model; score the answers saved so far")
    parser.add_argument("--out-dir", default=GENERATED_DIR)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    args = parser.parse_args(argv)

    rows = base.load_rows(os.path.join(args.out_dir, "clause_types.jsonl"))
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    train_vectors = base.embed([r["text"] for r in train], os.path.join(args.cache_dir, "train_vectors.npy"))
    oof = base.out_of_fold_probabilities(train_vectors, train, 1.0)
    cutoffs = {t: flt.recall_cutoff(np.array([t in r["types"] for r in train]), oof[t]) for t in base.TYPES}
    tuned = base.tune_thresholds(train_vectors, train, 1.0, oof=oof)
    examples = flt.pick_examples(train, oof)
    key = llm.load_key() if (args.api_url == llm.GROQ_API_URL and not args.score_only) else None
    model_slug = args.model.replace("/", "_").replace(":", "_")

    if args.phase == "select":
        select_phase(train, oof, cutoffs, tuned, examples, args, key, model_slug)
        return
    test_vectors = base.embed([r["text"] for r in test], os.path.join(args.cache_dir, "test_vectors.npy"))
    detectors = base.train_detectors(train_vectors, train, 1.0)
    sample = base.load_rows(os.path.join(args.out_dir, "eval_sample.jsonl"))
    position = {flt.chunk_id(r): i for i, r in enumerate(test)}
    sample_vectors = test_vectors[[position[flt.chunk_id(r)] for r in sample]]
    probs = {t: detectors[t].predict_proba(sample_vectors)[:, 1] for t in base.TYPES}
    final_phase(test, sample, probs, cutoffs, tuned, examples, args, key, model_slug)


if __name__ == "__main__":
    main()
