#!/usr/bin/env python3
"""
qbitd - QBIT node with an external high-performance miner.

Consensus, serialization and networking stay in the upstream reference node
(repo/qbit.py). This wrapper replaces only the nonce search: it hands the
external miner the exact header prefix the node itself produced, so the miner
cannot build a block the node would reject.

    python qbitd.py --genesis repo/genesis.json --mine wallet.json
"""
import argparse
import os
import random
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# Find the upstream reference implementation. Set QBIT_SRC, or keep qbit.py in
# this directory, in ./repo, or one level up.
for _cand in filter(None, [os.environ.get("QBIT_SRC"), HERE,
                           os.path.join(HERE, "repo"),
                           os.path.dirname(HERE),
                           os.path.join(os.path.dirname(HERE), "repo")]):
    if os.path.exists(os.path.join(_cand, "qbit.py")):
        sys.path.insert(0, _cand)
        break
else:
    raise SystemExit("qbit.py not found. Set QBIT_SRC to the directory holding it.")

import qbit  # noqa: E402

DEFAULT_MINER = os.path.join(os.path.dirname(HERE), "target", "release",
                             "qbit-miner.exe" if os.name == "nt" else "qbit-miner")


class ExternalMiner:
    """Talks to the Rust miner over a line protocol on stdin/stdout."""

    def __init__(self, cmd, log):
        self.cmd = cmd
        self.log = log
        self.proc = None
        self.hashrate = 0.0
        self.found = {}          # job id -> nonce
        self.lock = threading.Lock()
        self.alive = False

    def start(self):
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.alive = True
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "found" and len(parts) == 3:
                with self.lock:
                    self.found[int(parts[1])] = int(parts[2])
            elif parts[0] == "rate" and len(parts) == 2:
                try:
                    self.hashrate = float(parts[1])
                except ValueError:
                    pass
            else:
                self.log("[miner] " + line.rstrip())
        self.alive = False
        self.hashrate = 0.0
        self.log("[miner] process ended")

    def send_job(self, job_id, prefix, target_hex, nonce_start):
        with self.lock:
            self.found.clear()
        self.proc.stdin.write(
            f"job {job_id} {prefix.hex()} {target_hex} {nonce_start}\n")
        self.proc.stdin.flush()

    def take(self, job_id):
        with self.lock:
            return self.found.pop(job_id, None)

    def stop(self):
        try:
            self.proc.stdin.write("exit\n")
            self.proc.stdin.flush()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


class MiningNode(qbit.Node):
    """Upstream node with the inner nonce loop delegated to the external miner."""

    def __init__(self, *a, miner_cmd=None, **kw):
        super().__init__(*a, **kw)
        self.miner_cmd = miner_cmd
        self.blocks_found = 0
        self.my_blocks = []      # (height, hash) of blocks we submitted and got accepted
        self.reorg_lost = 0      # our blocks dropped from the chain by a reorg
        self.foreign_blocks = 0  # blocks mined by an address other than ours

    def _mine_loop(self):
        ext = ExternalMiner(self.miner_cmd, self.log)
        ext.start()
        job_id = 0
        try:
            while self.running:
                if not ext.alive:
                    self.log("[mining] miner process is gone, restarting in 5s")
                    time.sleep(5)
                    ext = ExternalMiner(self.miner_cmd, self.log)
                    ext.start()
                    continue

                with self.lock:
                    b, txs = self.make_template()
                    tip, ntx = self.chain.tip_hash(), len(self.mempool)
                target = int(b["target"], 16)
                job_id += 1
                ext.send_job(job_id, qbit.header_prefix(b), b["target"],
                             random.getrandbits(62))

                t0, found = time.time(), None
                while self.running:
                    found = ext.take(job_id)
                    if found is not None:
                        break
                    self.hashrate = ext.hashrate
                    el = time.time() - t0
                    if (self.chain.tip_hash() != tip or el > 30
                            or (len(self.mempool) != ntx and el > 3)
                            or not ext.alive):
                        break
                    time.sleep(0.02)

                if found is None:
                    continue

                b["nonce"] = found
                b["hash"] = qbit.pow_hash(b)
                b["txs"] = txs
                # Independent check before the block goes anywhere: a miner bug
                # must never turn into a rejected block or a wasted template.
                if int(b["hash"], 16) > target:
                    self.log(f"[mining] miner returned a nonce that does not meet "
                             f"the target (job {job_id}); ignoring")
                    continue
                r = self.submit_block(b)
                if r.get("ok"):
                    self.blocks_found += 1
                    self.my_blocks.append((b["height"], b["hash"]))
                    self.log(f"[mined] height {b['height']} "
                             f"({self.blocks_found} found this run)")
                else:
                    self.log(f"[mining] block {b['height']} not accepted: {r.get('error')}")
        finally:
            ext.stop()

    def serve(self):
        srv = super().serve()
        threading.Thread(target=self._seed_watchdog, daemon=True).start()
        threading.Thread(target=self._reorg_watchdog, daemon=True).start()
        return srv

    def _reorg_watchdog(self):
        """Report at once when one of our blocks leaves the chain, and count
        blocks mined by anyone else. A silent reorg can waste hours, so this
        lands loudly in the log."""
        while self.running:
            try:
                idx = self.chain.index
                lost = sum(1 for _, h in self.my_blocks if h not in idx)
                if lost > self.reorg_lost:
                    self.log(f"[!! REORG !!] {lost - self.reorg_lost} of our blocks "
                             f"were dropped from the chain ({lost} in total). "
                             f"A chain with more work has appeared.")
                    self.reorg_lost = lost
                foreign = sum(1 for b in self.chain.blocks if b["miner"] != self.miner)
                if foreign > self.foreign_blocks:
                    self.log(f"[foreign miner] received {foreign - self.foreign_blocks} "
                             f"block(s) mined by another address ({foreign} in total)")
                    self.foreign_blocks = foreign
            except Exception:
                pass
            time.sleep(10)

    def _seed_watchdog(self):
        """Upstream discover() drops a peer for good after ten consecutive
        failures. If that happens while the only seed is down, the node can
        never meet it again, so re-add the genesis seeds periodically."""
        seeds = [qbit.clean_url(s) for s in self.chain.g.get("seeds", []) if s]
        while self.running:
            for s in seeds:
                if s and s != self.public_url and s not in self.peers:
                    self.peers[s] = 0
                    self.log(f"[seed] {s[:28]}... put back on the retry list")
            time.sleep(60)

    def info(self):
        d = super().info()
        d["miner"] = "external"
        d["blocks_found"] = self.blocks_found
        d["reorg_lost"] = self.reorg_lost
        d["foreign_blocks"] = self.foreign_blocks
        return d


def main():
    p = argparse.ArgumentParser(prog="qbitd", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--genesis", default="genesis.json")
    p.add_argument("--data", default=os.path.join(HERE, "data"))
    p.add_argument("--port", type=int, default=8800)
    p.add_argument("--peers", help="comma-separated peer URLs")
    p.add_argument("--public-url")
    p.add_argument("--mine", help="wallet file or address that receives the rewards")
    p.add_argument("--tor-proxy")
    p.add_argument("--bind", default="0.0.0.0")
    p.add_argument("--miner", default=DEFAULT_MINER, help="path to the external miner")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--cpu-threads", type=int, default=-1)
    p.add_argument("--gpu-blocks", type=int, default=0)
    p.add_argument("--gpu-index", type=int, default=0)
    a = p.parse_args()

    qbit.set_tor_proxy(a.tor_proxy)
    with open(a.genesis) as f:
        import json
        g = json.load(f)

    cmd = [a.miner, "--device", a.device, "--gpu-index", str(a.gpu_index)]
    if a.cpu_threads >= 0:
        cmd += ["--cpu-threads", str(a.cpu_threads)]
    if a.gpu_blocks > 0:
        cmd += ["--gpu-blocks", str(a.gpu_blocks)]

    if a.mine and not os.path.exists(a.miner):
        raise SystemExit(f"miner binary not found: {a.miner}\n"
                         f"build it first:  build.cmd (Windows) or cargo build --release")

    c = qbit.Chain(g, a.data)
    miner_addr = qbit.addr_arg(a.mine) if a.mine else None
    node = MiningNode(c, a.port, (a.peers or "").split(","), miner_addr,
                      a.public_url, 1, bind=a.bind, miner_cmd=cmd)
    if qbit.TOR_PROXY:
        print(f"outgoing connections go through SOCKS5 at "
              f"{qbit.TOR_PROXY[0]}:{qbit.TOR_PROXY[1]}")
    srv = node.serve()

    def stop(*_):
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, stop)
    except (ValueError, AttributeError):
        pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nnode stopped")
    finally:
        node.running = False
        time.sleep(0.5)


if __name__ == "__main__":
    main()
