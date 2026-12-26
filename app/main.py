import base64
import sys

DEFAULT_RANKS = {bytes([i]): i for i in range(256)}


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
    parts = [data[i:i + 1] for i in range(len(data))]
    while True:
        best = None
        for i in range(len(parts) - 1):
            rank = ranks.get(parts[i] + parts[i + 1])
            if rank is not None and (best is None or rank < best[0]):
                best = (rank, i)
        if best is None:
            break
        i = best[1]
        parts[i:i + 2] = [parts[i] + parts[i + 1]]
    return [ranks[part] for part in parts]


def encode(text, ranks):
    return bpe_merge(text.encode("utf-8"), ranks)


def decode(ids, ranks):
    id_to_bytes = {rank: token for token, rank in ranks.items()}
    data = b"".join(id_to_bytes[i] for i in ids)
    return data.decode("utf-8", errors="replace")


def main():
    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)
    command, args = sys.argv[1], sys.argv[2:]
    ranks = DEFAULT_RANKS
    if args[:1] == ["--ranks"]:
         ranks = load_ranks(args[1])
         args = args[2:]
    if command == "encode":
         text = args[0]
         print(" ".join(str(r) for r in encode(text, ranks)))
    elif command == "decode":
         text = decode((int(a) for a in args), ranks)
         sys.stdout.buffer.write((text + "\n").encode("utf-8"))
         sys.stdout.buffer.flush()
    else:
         print(f"Unknown command: {command}", file=sys.stderr)
         sys.exit(1)


if __name__ == "__main__":
    main()
