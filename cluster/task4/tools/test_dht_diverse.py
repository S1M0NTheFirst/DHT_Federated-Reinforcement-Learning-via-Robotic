"""Local check of the DHT record placement: 24 peers on 4 loopback "machines"
(127.0.0.1-4), 60 records; how many machines hold each record, and which
lookups succeed after 1 or 2 machines stop. Usage: test_dht_diverse.py base|diverse [after [case,case]]; "after" also writes 60 records
once the machines are down (the rvfail study)."""
import asyncio, importlib.util, itertools, os, random, sys, time
H = os.path.dirname(os.path.abspath(__file__))
mode = sys.argv[1]
p = (os.path.join(H, "..", "dht_diverse", "exp1_dht_host.py") if mode == "diverse" else
     os.path.join(H, "..", "..", "task3", "exp1_source_failure", "exp1_dht_host.py"))
s = importlib.util.spec_from_file_location("h", p); h = importlib.util.module_from_spec(s)
sys.modules["h"] = h; s.loader.exec_module(h)
b = getattr(h, "base", h)
K, AL = (12, 12) if mode == "diverse" else (3, 3)
PORT = 24100 if mode == "diverse" else 24200
random.seed(1)


async def ring(port):
    peers = []
    for g in range(24):
        sv = b.CountingServer(K, AL, 0.3)
        await sv.listen(port + g % 6, interface=f"127.0.0.{1 + g // 6}")
        sv.m = g // 6
        if g:
            await sv.bootstrap([("127.0.0.1", port)])
        peers.append(sv)
    for sv in peers:
        await b.refresh(sv)
    return peers


async def main():
    for i, down in enumerate([(), (1,), (3,), (0, 1), (1, 2), (2, 3)]):
        if len(sys.argv) > 3 and str(i) not in sys.argv[3].split(","):
            continue
        peers = await ring(PORT + 10 * i)
        keys = [f"t{i}:{j}" for j in range(60)]
        for k in keys:
            assert (await h.routed_put(random.choice(peers), k, "v" + k))[0]
        held = [len({sv.m for sv in peers if sv.storage.get(b.digest(k))}) for k in keys]
        for sv in peers:
            if sv.m in down:
                # drop packets, socket open: on Windows a closed UDP port resets
                # the SENDER's socket, which a dead machine does not do
                sv.protocol.datagram_received = lambda *a: None
        up = [sv for sv in peers if sv.m not in down]
        if len(sys.argv) > 2:              # rvfail: records written after the failure too
            pms, acks = [], []
            for k in [f"p{i}:{j}" for j in range(60)]:
                t = time.perf_counter()
                r = await h.routed_put(random.choice(up), k, "v" + k)
                pms.append((time.perf_counter() - t) * 1000); acks.append(r[1])
                keys.append(k)
            print(mode, "puts after failure: ok", sum(x > 0 for x in acks), "/60 median copies",
                  sorted(acks)[30], "median/max ms", round(sorted(pms)[30]), round(max(pms)))
        ok, ms = 0, []
        for k in keys:
            t = time.perf_counter()
            ok += (await b.routed_get(random.choice(up), k)) == "v" + k
            ms.append((time.perf_counter() - t) * 1000)
        print(mode, "machines down", down, f"found {ok}/{len(keys)}", "machines per record min/mean",
              min(held), round(sum(held) / 60, 2), "median get ms", round(sorted(ms)[len(ms) // 2], 1), flush=True)
        for sv in peers:
            sv.stop()

asyncio.run(main())
