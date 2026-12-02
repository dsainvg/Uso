"""Short matched experiment: exact field NLL versus all-position shortlist NLL."""

import json
import random
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from uso.compact import CompactModel, checkpoint_config, encode, slots, supervised_slots
from uso.storage import rows
from uso.token_branch import beam_value, gold_branches, paths, shortlist_loss


def canon(v):
    return " ".join(v.casefold().split()) if isinstance(v, str) else v


def measure(model, records, widths=(1, 4), *, contrast_pairs=False):
    out = {}
    for k in widths:
        correct = present = field_hits = fields = 0
        pair_hits = {}
        for start in range(0, len(records), 16):
            batch = records[start : start + 16]
            gens = [slots(r) for r in batch]
            pending = {i: next(g) for i, g in enumerate(gens)}
            hits = [True] * len(batch)
            while pending:
                work = []
                next_pending = {}
                for i, (req, path) in pending.items():
                    try:
                        e = encode(model.tokenizer, req, 512)
                    except ValueError as exc:
                        if "exceeds" not in str(exc):
                            raise
                        hits[i] = False
                        continue
                    work.append((i, path[-1], e))
                if work:
                    with torch.no_grad():
                        pr = model([e for _, _, e in work]).softmax(-1).tolist()
                    for (i, name, e), probs in zip(work, pr, strict=True):
                        v = beam_value(paths(model.tokenizer, e[2]), e[2], probs, k)
                        gold = batch[i]["target"][name]
                        good = canon(v) == canon(gold)
                        hits[i] &= good
                        field_hits += good
                        fields += 1
                        present += gold is not None and v is None
                        try:
                            next_pending[i] = gens[i].send({"value": v})
                        except StopIteration:
                            pass
                pending = next_pending
            correct += sum(hits)
            if contrast_pairs:
                for row, hit in zip(batch, hits, strict=True):
                    pair = row["contrast_id"]
                    pair_hits[pair] = pair_hits.get(pair, True) and hit
        out[str(k)] = {
            "exact": correct,
            "n": len(records),
            "correct_scored_fields": field_hits,
            "scored_fields": fields,
            "false_empty": present,
        }
        if contrast_pairs:
            out[str(k)].update(pairs=len(pair_hits), both_exact=sum(pair_hits.values()))
    return out


def main():
    torch.manual_seed(17)
    m = CompactModel("cuda").eval()
    train = list(rows("pairs.jsonl"))
    dev = list(rows("dev.jsonl"))
    # Select before fitting, balanced across the four domains.
    valid = [
        r
        for d in sorted({r["domain"] for r in dev})
        for r in [x for x in dev if x["domain"] == d][:48]
    ]
    prepared = []
    for step in range(48):
        rng = random.Random(80317 + step)
        batch = []
        while len(batch) < 64:
            doc = rng.choice(train)
            pair = []
            for r in supervised_slots([doc]):
                try:
                    e = encode(m.tokenizer, r, 512)
                except ValueError as exc:
                    if "exceeds" not in str(exc):
                        raise
                    break
                mask = [canon(v) == canon(r["target"]) for v in e[2]]
                if not any(mask):
                    break
                p = gold_branches(paths(m.tokenizer, e[2]), mask.index(True))
                pair.append((e, mask, p))
            if len(pair) == 2:
                batch.extend(pair)
        prepared.append(batch)
    result = {}
    for arm in ("field_only", "top4_all_positions", "top4_only", "weighted_only", "weighted_blend"):
        m.heads.load_state_dict(load_file("heads.safetensors"))
        opt = torch.optim.AdamW(m.heads.parameters(), lr=0.00015)
        start = time.monotonic()
        for step, batch in enumerate(prepared, 1):
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(batch), 16):
                examples, masks, plans = zip(*batch[j : j + 16])
                s = m(examples)
                mask = torch.nn.utils.rnn.pad_sequence(
                    [torch.tensor(x) for x in masks], batch_first=True
                ).to(s.device)
                field = s.logsumexp(-1) - s.masked_fill(~mask, -torch.inf).logsumexp(-1)
                objective = field
                if arm != "field_only":
                    token_loss = shortlist_loss(s, plans, 4, weighted_pairs=arm.startswith("weighted"))
                    objective = (
                        token_loss
                        if arm in ("top4_only", "weighted_only")
                        else 0.65 * field + 0.35 * token_loss
                    )
                (objective.sum() / 64).backward()
            torch.nn.utils.clip_grad_norm_(
                m.heads.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            if step % 12 == 0:
                print(arm, step, flush=True)
        seconds = time.monotonic() - start
        folder = Path(arm)
        folder.mkdir(exist_ok=True)
        save_file(
            {k: v.cpu() for k, v in m.heads.state_dict().items()},
            str(folder / "heads.safetensors"),
        )
        (folder / "config.json").write_text(json.dumps(checkpoint_config(m, 512)))
        result[arm] = {"training_seconds": seconds, "decode_width": measure(m, valid)}
        Path("scores.json").write_text(json.dumps(result, indent=2))
        print(arm, result[arm], flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
