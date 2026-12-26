import base64
import heapq
import sys

import regex

DEFAULT_RANKS = {bytes([i]): i for i in range(256)}

GPT2_PATTERN = regex.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s"""
)

CL100K_PATTERN = regex.compile(
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""
)


def special_regex(special_tokens):
    if not special_tokens:
        return regex.compile(r"(?!)")
    tokens = sorted(special_tokens, key=len, reverse=True)
    return regex.compile("|".join(regex.escape(t) for t in tokens))


def make_encoding(pattern, special_tokens):
    return {
        "pattern": pattern,
        "special_tokens": special_tokens,
        "special_regex": special_regex(special_tokens),
    }


ENCODINGS = {
    "gpt2": make_encoding(GPT2_PATTERN, {}),
    "cl100k_base": make_encoding(CL100K_PATTERN, {
        "<|endoftext|>": 100257,
        "<|fim_prefix|>": 100258,
        "<|fim_middle|>": 100259,
        "<|fim_suffix|>": 100260,
        "<|endofprompt|>": 100276,
    }),
}


def load_ranks(path):
    ranks = {}
    with open(path, encoding="ascii") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            token, rank = line.split(" ")
            ranks[base64.b64decode(token)] = int(rank)
    return ranks


def bpe_merge(data, ranks):
    n = len(data)
    if n == 0:
        return []
    end = list(range(1, n + 1))
    prev = list(range(-1, n - 1))
    heap = []
    for a in range(n - 1):
        rank = ranks.get(data[a:a + 2])
        if rank is not None:
            heap.append((rank, a, a + 1, a + 2))
    heapq.heapify(heap)
    while heap:
        _, a, b, c = heapq.heappop(heap)
        # Stale: a part was merged since this entry was pushed, so a..b or
        # b..c no longer exists as a part.
        if end[a] != b or end[b] != c:
            continue
        end[a] = c
        end[b] = -1
        if c < n:
            prev[c] = a
            d = end[c]
            rank = ranks.get(data[a:d])
            if rank is not None:
                heapq.heappush(heap, (rank, a, c, d))
        p = prev[a]
        if p >= 0:
            rank = ranks.get(data[p:c])
            if rank is not None:
                heapq.heappush(heap, (rank, p, a, c))
    result = []
    i = 0
    while i < n:
        j = end[i]
        result.append(ranks[data[i:j]])
        i = j
    return result


def split_pieces(text, pattern):
    return pattern.findall(text)


def encode_ordinary(text, ranks, pattern):
    result = []
    for piece in split_pieces(text, pattern):
        result.extend(bpe_merge(piece.encode("utf-8"), ranks))
    return result


def encode(text, ranks, encoding, allowed_special=False):
    result = []
    start = 0
    for match in encoding["special_regex"].finditer(text):
        token = match.group()
        if not allowed_special:
            raise ValueError(
                f"Encountered text corresponding to disallowed special token '{token}'"
            )
        result.extend(encode_ordinary(text[start:match.start()], ranks, encoding["pattern"]))
        result.append(encoding["special_tokens"][token])
        start = match.end()
    result.extend(encode_ordinary(text[start:], ranks, encoding["pattern"]))
    return result


def decode(ids, ranks, special_tokens={}):
    id_to_bytes = {rank: token for token, rank in ranks.items()}
    for token, rank in special_tokens.items():
        id_to_bytes[rank] = token.encode("utf-8")
    data = b"".join(id_to_bytes[i] for i in ids)
    return data.decode("utf-8", errors="replace")


def main():
    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)
    command, args = sys.argv[1], sys.argv[2:]
    ranks_path = None
    encoding = "gpt2"
    allowed_special = None
    while args[:1] in (["--ranks"], ["--encoding"], ["--allowed-special"]):
         if args[0] == "--ranks":
              ranks_path = args[1]
         elif args[0] == "--encoding":
              encoding = args[1]
         else:
              allowed_special = args[1]
         args = args[2:]
    if encoding not in ENCODINGS:
         print(f"Unknown encoding: {encoding}", file=sys.stderr)
         sys.exit(1)
    if allowed_special not in (None, "all"):
         print(f"Unknown --allowed-special value: {allowed_special}", file=sys.stderr)
         sys.exit(1)
    enc = ENCODINGS[encoding]
    ranks = load_ranks(ranks_path) if ranks_path else DEFAULT_RANKS
    if command == "encode":
         text = args[0]
         try:
              ids = encode(text, ranks, enc, allowed_special == "all")
         except ValueError as e:
              print(e, file=sys.stderr)
              sys.exit(1)
         print(" ".join(str(r) for r in ids))
    elif command == "decode":
         text = decode((int(a) for a in args), ranks, enc["special_tokens"])
         sys.stdout.buffer.write((text + "\n").encode("utf-8"))
         sys.stdout.buffer.flush()
    else:
         print(f"Unknown command: {command}", file=sys.stderr)
         sys.exit(1)


if __name__ == "__main__":
    main()
