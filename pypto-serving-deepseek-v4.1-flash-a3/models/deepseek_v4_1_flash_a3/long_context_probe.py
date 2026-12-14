"""Build a reproducible, exact-length lookup task for an A3 numerical replay."""

import hashlib
import re

from serving.encoding import EOS_TOKEN, encode_messages


def retrieval_prompt(tokenizer, length):
    if length <= 8192:
        raise ValueError("The retrieval fixture is intended for prompts longer than 8192 tokens")
    page_size = 128
    marker = "{LOG_ENTRIES}"
    message = (
        "Read the maintenance log. Three labelled checkpoints each specify a single digit.\n"
        + marker
        + "\nWhat are the digits for checkpoints Alder, Birch, and Cedar, in that order? "
        "Reply with exactly three digits and nothing else."
    )
    prefix, question = encode_messages([dict(role="user", content=message)]).split(marker)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prefix, question = encode(prefix), encode(question)
    filler = encode(" The crew inspected the station, recorded the observations in the daily ledger, "
                    "and left the equipment ready for the next shift.") * page_size
    ids = []
    for page in range((length + page_size - 1) // page_size):
        header = encode(f"\nMaintenance record {page:05d}.\n")
        ids.extend(header + filler[:page_size - len(header)])
    del ids[length:]
    ids[:len(prefix)] = prefix
    ids[-len(question):] = question

    tags = ("Alder", "Birch", "Cedar")
    # Distinct answers per fixture. The question includes only the labels.
    digits = sorted("0123456789", key=lambda digit: hashlib.sha256(
        f"ds41-lookup-v1:{length}:{digit}".encode()).digest())[:len(tags)]
    edge = min(8192, length // 8)
    offsets = [edge - 2, length // (2 * page_size) * page_size - 1, length - edge + 1]
    for tag, digit, start in zip(tags, digits, offsets, strict=True):
        fact = encode(f"\nCheckpoint {tag}: its assigned digit is {digit}.\n")
        if not len(prefix) <= start < start + len(fact) <= length - len(question):
            raise ValueError("Lookup fact overlaps the question or the chat header")
        ids[start:start + len(fact)] = fact
    return ids, dict(fixture="ds41-lookup-v1", offsets=offsets, expected="".join(digits))


def score_retrieval(tokenizer, token_ids, decode_inputs, probe):
    if list(decode_inputs) != list(token_ids[:-1]):
        return {**probe, "scored": False, "reason": "teacher-forced history differs from greedy output"}
    eos = tokenizer.token_to_id(EOS_TOKEN)
    end = token_ids.index(eos) if eos in token_ids else len(token_ids)
    text = tokenizer.decode(token_ids[:end], skip_special_tokens=False)
    answer = re.fullmatch(r"\s*([0-9])\s*([0-9])\s*([0-9])\s*[.!]?\s*", text)
    observed = "".join(answer.groups()) if answer else None
    return {**probe, "scored": True, "answer": observed, "text": text, "correct": observed == probe["expected"]}
