"""随机性地基：同样的 ``parts`` 必得同样的值，且**跨进程**稳定。

最后一条是关键：内置 ``hash()`` 对 str 加盐，同一个字符串在不同
``PYTHONHASHSEED`` 下哈希不同。本文件用子进程实际验证这一点没有渗进来。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from representationfactory.rng import derive_seed, make_rng, stable_hash64

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
MASK64 = (1 << 64) - 1


def test_derive_seed_is_deterministic() -> None:
    assert derive_seed("a", 1, "b") == derive_seed("a", 1, "b")


def test_derive_seed_is_order_sensitive() -> None:
    assert derive_seed("a", "b") != derive_seed("b", "a")


def test_derive_seed_is_64bit() -> None:
    seed = derive_seed("anything")
    assert 0 <= seed <= MASK64


def test_make_rng_repeats_same_sequence() -> None:
    a = make_rng("corpus", 7)
    b = make_rng("corpus", 7)
    assert [a.random() for _ in range(5)] == [b.random() for _ in range(5)]


def test_make_rng_differs_by_part() -> None:
    a = make_rng("corpus", 7)
    b = make_rng("corpus", 8)
    assert a.random() != b.random()


def test_stable_hash64_is_64bit_and_deterministic() -> None:
    value = stable_hash64("词形", 3)
    assert 0 <= value <= MASK64
    assert value == stable_hash64("词形", 3)


def test_stable_hash64_is_order_sensitive() -> None:
    assert stable_hash64("a", "b") != stable_hash64("b", "a")


def test_noise_vector_matches_direct_rng_and_is_cached() -> None:
    from representationfactory.model import _noise_vector

    rng = make_rng("noise", 20260930, 3, 5)
    expected = [rng.gauss(0.0, 0.15) for _ in range(6)]
    got = _noise_vector(20260930, 3, 5, 0.15, 6)
    assert list(got) == expected
    assert _noise_vector(20260930, 3, 5, 0.15, 6) is got


def test_no_dependence_on_python_hash_seed() -> None:
    """改变 ``PYTHONHASHSEED``，派生值必须完全不变。"""
    code = (
        "from representationfactory.rng import derive_seed, stable_hash64;"
        "print(derive_seed('a', 'b'), stable_hash64('词形', 3))"
    )
    outputs = set()
    for hash_seed in ("0", "1", "12345"):
        env = dict(os.environ)
        old = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(SRC) + (os.pathsep + old if old else "")
        env["PYTHONHASHSEED"] = hash_seed
        env["PYTHONIOENCODING"] = "utf-8"
        r = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert r.returncode == 0, r.stderr
        outputs.add(r.stdout.strip())
    assert len(outputs) == 1, outputs
