import sys


def encode(text):
    return list(text.encode("utf-8"))


def decode(ids):
    return bytes(ids).decode("utf-8", errors="replace")


def main():
    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)
    command, args = sys.argv[1], sys.argv[2:]
    if command == "encode":
         text = args[0]
         print(" ".join(str(b) for b in encode(text)))
    elif command == "decode":
         text = decode(int(a) for a in args)
         sys.stdout.buffer.write((text + "\n").encode("utf-8"))
         sys.stdout.buffer.flush()
    else:
         print(f"Unknown command: {command}", file=sys.stderr)
         sys.exit(1)


if __name__ == "__main__":
    main()
