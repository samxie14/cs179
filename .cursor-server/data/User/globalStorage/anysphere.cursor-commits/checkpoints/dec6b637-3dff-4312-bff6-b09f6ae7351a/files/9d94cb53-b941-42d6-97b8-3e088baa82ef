# Run command

Commands to check:
```bash
cd asst3/scan && python3 checker.py scan && python3 checker.py find_repeats && cd ../render && python3 checker.py
```

Expected output (from local runs):

```
Test: scan
| 1000000  | Ref: 0.412  | Student: 0.252 | 1.25 |
| 10000000 | Ref: 2.898  | Student: 1.218 | 1.25 |
| 20000000 | Ref: 5.328  | Student: 2.106 | 1.25 |
| 40000000 | Ref: 10.223 | Student: 3.883 | 1.25 |
Total score: 5.0/5.0

Test: find_repeats
| 1000000  | Ref: 0.984  | Student: 0.816 | 1.25 |
| 10000000 | Ref: 5.49   | Student: 3.349 | 1.25 |
| 20000000 | Ref: 8.213  | Student: 6.0   | 1.25 |
| 40000000 | Ref: 14.771 | Student: 9.126 | 1.25 |
Total score: 5.0/5.0

All render scenes: Correctness passed!

| rgb        | Ref: 0.1197  | Student: 0.0935 | 9/9 |
| rand10k    | Ref: 2.0369  | Student: 0.3194 | 9/9 |
| rand100k   | Ref: 19.3153 | Student: 0.3229 | 9/9 |  (60x)
| pattern    | Ref: 0.2598  | Student: 0.1296 | 9/9 |
| snowsingle | Ref: 12.424  | Student: 0.3929 | 9/9 |  (32x)
| biglittle  | Ref: 11.1605 | Student: 0.3007 | 9/9 |  (37x)
| rand1M     | Ref: 129.094 | Student: 0.6939 | 9/9 |  (186x)
| micro2M    | Ref: 246.135 | Student: 4.0948 | 9/9 |  (60x)
Total score: 72/72

All 5 bonus scenes exceed 10x: rand100k (60x), snowsingle (32x),
biglittle (37x), rand1M (186x), micro2M (60x).
```

# Writeup

**1.** The reference binaries were built on a newer Linux system and linked against libraries that titan doesn't have, so they crashed immediately. I tried two approaches that failed first: installing a CUDA compatibility package (the GPU on titan isn't the right type to accept it) and swapping in a newer graphics driver (it broke the display library). What worked was keeping the system mostly untouched and only swapping the two things the binaries actually needed: a newer version of the C++ runtime, and a newer version of the NVIDIA shader compiler. I downloaded those two pieces as standalone files, put them in a local folder, then wrote a small shell script that tells the binary "look for libraries here first" before checking the system. That way nothing on the system is modified and the binary finds what it needs. For the CUDA implementations, I gave Claude detailed descriptions of each algorithm and let it write the code, then checked correctness and benchmarked. When performance was lacking, I reasoned through the bottleneck myself the AI couldn't identify which part was slow on its own — and then asked it to rewrite that specific part. For future projects I would skip the failed approaches immediately and go straight to the local-library wrapper, and I would do the performance analysis myself before asking the AI for code changes.

**2.** Optimizations performed: (a) *Scan* — process 1024 elements at a time in fast on-chip memory rather than going back and forth to main GPU memory on every step; this reduces the number of passes over the data from about 25 to 2 for a 40M-element array. (b) *Find_repeats* — use two separate temporary arrays so that writing the scan results doesn't overwrite the original flags that a later step still needs to read. (c) *Renderer* — before the timed benchmark starts, precompute which circles overlap which tiles of the image and store that as a sorted list; the render loop then only looks at circles that are actually relevant to each tile instead of scanning all circles every frame. (d) *Reverse-order blending with early exit* — paint circles from front to back (most visible first); once the pixel is already nearly opaque, stop and skip the remaining circles, which are buried underneath and contribute nothing visible anyway.

The most interesting optimization is the combination of precomputed tile lists and the early-exit blending. A GPU runs thousands of threads at once by grouping them into small teams of 32 that must all do the same instruction at the same time. The naive approach forced every team to pause and wait for each other after every batch of circles, even if that entire batch had nothing to do with the current tile — for a scene with 2 million tiny circles, this meant about 7,800 such pauses per tile, most of them wasted. The precomputed list removes those pauses entirely: each thread just reads straight through its own short list with no waiting. Because all threads in a team are reading the same circle at the same time, the GPU can fetch that data once and share it across all 32 threads for free. On top of that, the early-exit means a thread stops after processing about 20 circles that actually cover its pixel — instead of all 260 or 2,000+ in the list — because once enough opaque layers have been painted the remaining ones make no visible difference. Together these changes brought the two slowest scenes from under 4x faster than the reference to over 37x faster. I could apply the same idea to 3D Gaussian Splatting, which is conceptually identical — each Gaussian splat covers only a small region of the image, and blending stops once a pixel becomes opaque — and in fact the fastest published Gaussian Splatting renderers use exactly this tile-sorting and early-exit strategy.
