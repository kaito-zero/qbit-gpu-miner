# qbit-gpu-miner

A GPU miner for [QBIT](https://codeberg.org/qbitcore/qbit), the proof-of-work
cash system with hash-based signatures. The reference implementation mines in
pure Python; this one searches nonces on the GPU with CUDA, and on the CPU with
a multi-threaded fallback.

Consensus, serialization and networking stay in the upstream node. This miner
is handed a ready-made block header prefix and only looks for a nonce, so it
cannot produce a block the node would reject.

## Measured

| Miner | Hardware | Hashrate |
|---|---|---|
| This miner, CUDA | GeForce GTX 1060 3GB (2016) | 236 MH/s |
| This miner, CPU only | Core i5-7500, 3 threads | 6 MH/s |
| Reference `qbit.py` | Core i5-7500, 4 cores | 3 to 4 MH/s |

Roughly 60 to 80 times the reference miner on the same machine. Sustained over
60 hours of continuous mining the effective rate was 234.8 MH/s.

## Why it is this fast

The proof-of-work is

```
sha3_256(b"qbit-pow" + canon(header) + nonce.to_bytes(8, "big"))
```

The nonce is the last 8 bytes of the message and the header prefix is 422 to 426
bytes. SHA3-256 absorbs 136 bytes per permutation, so the first three blocks
(408 bytes) are constant for a given template. Precompute the state after those
three permutations, XOR in the padded final block with the nonce bytes left as
zero, and upload the resulting 25 lanes once per template. Each candidate nonce
then costs exactly one Keccak-f[1600] permutation.

There is no memory access anywhere in the inner loop, so VRAM size is
irrelevant. A 3GB card is not handicapped.

The reference miner already uses the same midstate trick with `hashlib`, but
pays for a Python object copy, an `int.from_bytes` and process-pool IPC on every
nonce. That overhead, not the hashing, is what dominates it.

## Requirements

- Rust 1.70 or newer
- NVIDIA driver, and the CUDA toolkit for `nvcc` at build time
- Python 3.9 or newer, only if you use the node integration

No crates.io dependencies. The CUDA driver is loaded at run time through
`nvcuda.dll` or `libcuda.so.1`, so the binary also runs on machines with no
NVIDIA driver, falling back to the CPU.

## Build

```
cargo build --release
```

On Windows `nvcc` needs a host compiler, which is often outside `PATH`. The
build script locates it through `vswhere`, and `build.cmd` loads the MSVC
environment first if you prefer that route.

To build without the GPU kernel, set `QBIT_NO_CUDA=1`. To target another
architecture, set `QBIT_CUDA_ARCH`, for example `compute_86`. The default is
`compute_61`.

## Use

Benchmark and self-test:

```
./target/release/qbit-miner --bench 20
```

Mine against a node, using the integration in `node/`:

```
python node/qbitd.py --genesis genesis.json --mine my-wallet.json
```

`qbitd.py` subclasses the upstream `Node` and replaces only the inner nonce
loop. Point it at the reference implementation with `QBIT_SRC`, or keep
`qbit.py` beside it.

Options:

```
qbit-miner [--device auto|cpu|cuda] [--cpu-threads N] [--gpu-blocks N]
           [--gpu-iters N] [--gpu-index N] [--bench SECONDS]
```

## Correctness

The CUDA kernel and the Rust implementation are generated from one source of
truth and were verified byte for byte against Python's `hashlib.sha3_256` for
prefix lengths spanning the rate boundary. The miner runs that check at startup
and prints `selftest ok` before it searches anything.

`node/qbitd.py` recomputes `pow_hash` with the upstream code before a block goes
anywhere, and drops the solution if it does not meet the target. A miner bug
cannot turn into a rejected block.

## Line protocol

The miner reads jobs on stdin and writes results on stdout, so it can be driven
by anything.

```
in   job <id> <prefix_hex> <target_hex> <nonce_start>
in   exit
out  found <id> <nonce>
out  rate <hashes_per_second>
out  log <text>
```

## Notes on the protocol

Two observations from running this against the live chain.

The whitepaper says in section 10 that specialized hardware will eventually
outperform ordinary computers. For a single-permutation Keccak the gap is there
from the first day, not eventually. Every operation is bitwise logic and fixed
rotation, and rotations cost nothing in hardware while a GPU spends two funnel
shifts on each one. The 30-bit initial difficulty assumes about 9 MH/s, which a
decade-old mid-range GPU exceeds by a factor of 26.

`Node.discover()` in the reference implementation removes a peer permanently
after ten consecutive failures:

```python
if self.peers[p] >= 10:
    self.peers.pop(p, None)
```

Since `discover()` runs every 30 seconds, a node started while the only genesis
seed is unreachable loses its sole entry point in about five minutes and never
retries, even if that seed returns. `qbitd.py` works around this by putting the
genesis seeds back on the retry list periodically. Exempting genesis seeds from
eviction upstream would be a better fix.

## License

MIT. See `LICENSE`.
