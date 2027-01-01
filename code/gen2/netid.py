"""Identity of a network: the sha256 of its canonical JSON, the benchmark format without the name
(json.dumps of sizes, kind, layers [{W, b}], domain and, for value networks, clamp, with sort_keys=True; weights as the
float32 values of the shard, written as Python floats)."""
import hashlib, json


def canonical(n):
    return json.dumps({k: n[k] for k in ('sizes', 'kind', 'layers', 'domain', 'clamp') if k in n}, sort_keys=True)


def net_sha256(n):
    return hashlib.sha256(canonical(n).encode('utf-8')).hexdigest()
