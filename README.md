# microgpt.zig

A pure-stdlib, single-file, dependency-free Zig port of [microgpt.go](https://gist.github.com/jpfielding/2ec920dfe31d7c2ea48311632ef0cea3), which is itself a port of [Karpathy's microgpt.py](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95).

Scalar autograd + one-layer transformer + Adam + names.txt training + temperature-sampled inference, all in ~890 lines. Zig 0.15.2.

## Run

```bash
./build.sh        # release
./microgpt
```

First run fetches `names.txt` via `curl` (required on PATH). 1000 training steps then 20 inference samples. ~1.2s on Apple M-series.

## Why `build.sh` instead of `zig build`?

On macOS 26.x, Zig 0.15.2's host-target autodetection generates `aarch64-macos.26.4.1-none` and then fails to link `build.zig` itself against its bundled darwin libSystem stubs. `build.sh` sidesteps the issue by invoking `zig build-exe` directly with `-target aarch64-macos-none` (no OS version). Override with `ZIG=/path/to/zig`.

## Notes

- **Flat `std.ArrayList(Node)` autograd** over the GPA (not `ArenaAllocator` — the parameter-prefix truncation scheme requires mid-buffer shrink, which arenas don't support). Parameters are a reserved prefix, temporaries truncated via `shrinkRetainingCapacity(param_count)` each step.
- **Iterative postorder topo sort** with scratch buffers hoisted to `main` to avoid per-step allocator churn.
- **RNG differs from Go.** Both this port and the sibling [microgpt.rs](https://gist.github.com/jpfielding/2080b3da88357ee56eca38b0b4cdd462) use PCG-XSL-RR + Box-Muller and produce bit-identical output to each other, but Go's `math/rand/v2` uses PCG-DXSM + ziggurat. Loss trajectories will not match the Go reference.
- **Zero dependencies.** HTTP fallback shells out to `curl -fsSL`.
- **Leak-free.** `GeneralPurposeAllocator` reports zero leaks on exit.
