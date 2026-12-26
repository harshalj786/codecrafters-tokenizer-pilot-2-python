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

PATTERNS = {
    "gpt2": GPT2_PATTERN,
    "cl100k_base": CL100K_PATTERN,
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


def encode(text, ranks, pattern):
    result = []
    for piece in split_pieces(text, pattern):
        result.extend(bpe_merge(piece.encode("utf-8"), ranks))
    return result


def decode(ids, ranks):
    id_to_bytes = {rank: token for token, rank in ranks.items()}
    data = b"".join(id_to_bytes[i] for i in ids)
    return data.decode("utf-8", errors="replace")


def main():
    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)
    command, args = sys.argv[1], sys.argv[2:]
    ranks_path = None
    encoding = "gpt2"
    while args[:1] in (["--ranks"], ["--encoding"]):
         if args[0] == "--ranks":
              ranks_path = args[1]
         else:
              encoding = args[1]
         args = args[2:]
    if encoding not in PATTERNS:
         print(f"Unknown encoding: {encoding}", file=sys.stderr)
         sys.exit(1)
    ranks = load_ranks(ranks_path) if ranks_path else DEFAULT_RANKS
    if command == "encode":
         text = args[0]
         print(" ".join(str(r) for r in encode(text, ranks, PATTERNS[encoding])))
    elif command == "decode":
         text = decode((int(a) for a in args), ranks)
         sys.stdout.buffer.write((text + "\n").encode("utf-8"))
         sys.stdout.buffer.flush()
    else:
         print(f"Unknown command: {command}", file=sys.stderr)
         sys.exit(1)


if __name__ == "__main__":
    main()
