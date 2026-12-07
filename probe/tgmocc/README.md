# tgmocc: threadgroup-memory occupancy probe

Measures how many compute workgroups the GPU keeps resident at once for a given
amount of threadgroup (shared) memory per workgroup. From the resident count at
several sizes you get the threadgroup memory available per GPU core and the
granule allocations are rounded up to. Compilers can use these numbers to judge
whether shared memory or registers limit occupancy.

Each workgroup increments a live counter when it starts, records the highest
value, spins, then decrements the counter. With far more workgroups dispatched
than fit, the highest value is the number resident at once. Each size runs three
times and the maximum is kept.

```sh
cmake --build build --target gpubench-tgmocc
# wg_threads groups spin bytes...
build/bin/gpubench-tgmocc build/bin/tgmocc.spv 32 8192 20000 4096 8192 16384 32768
```

Use small workgroups (32 threads) for the capacity sweep, so threads and
registers are not the limit. Divide the resident count by the GPU core count to
get workgroups per core.

## Apple M5 Max (G17C B1, 40 cores), Borealis on Linux, 2026-11-28

32-thread workgroups:

| Bytes per workgroup | Resident | Per core |
| ---: | ---: | ---: |
| 4096 | 1120 | 28 |
| 8192 | 560 | 14 |
| 10400 | 400 | 10 |
| 12700 | 360 | 9 |
| 12740 | 320 | 8 |
| 16384 | 280 | 7 |
| 16400 | 240 | 6 |
| 19116 | 200 | 5 |
| 22936 | 160 | 4 |
| 28676 | 120 | 3 |
| 32768 | 120 | 3 |

Every row fits `per_core = floor(114688 / align(bytes, 64))`. So each core has
**112 KiB** of threadgroup memory, allocated in **64-byte** granules. The granule follows from two rows: at 10400 B, a 32-byte
granule would fit 11 per core (11 × 10400 = 114400), but the probe shows 10; at
12700 B, a 128-byte granule would fit only 8 (12800 × 9 > 114688), but the probe
shows 9.

With 128-thread workgroups the probe saturates near 7.75 per core (about 1000
threads per core): at 15696 B the result is 7 per core, as the formula predicts.
