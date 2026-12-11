# AscendC UB Vector Primitives: Alignment and Whole-Block Write Semantics (Verified on Real Ascend 950 / arch35 Devices)

This document records two UB vector primitive behaviors **verified on real devices** on Atlas 950 (Ascend950PR, CANN 9.1.0, bisheng, arch35). Neither of them **reports an error, aborts, or raises a warning**, but both silently write corrupted data, making them one of the hardest classes of problems to locate in vectorized implementations.

## 1. Vector Write Targets Must Be 32B Aligned, Otherwise They Are Silently Relocated

If the start address of `dst` of a vector instruction (`Duplicate`, `GatherMask`, the `Mul/Muls/Add/Sub` family, and so on) does not satisfy 32B alignment, the actual write position is **re-aligned upward to the next 32B boundary**, that is, written to an address not requested by the caller; the program continues to execute normally to completion.

```cpp
// Pre-fill the UB buffer with sentinel -999.0f using scalar SetValue, then read back element by element from GM for interpretation
Duplicate(re[8], 0.25f, 4);   // 8*4 = 32B, aligned   → values land exactly in re[8..12)
Duplicate(re[4], 0.25f, 4);   // 4*4 = 16B, unaligned → values land in re[8..12), re[4..8) keeps the sentinel
```

**Interpretation key point**: the symptom of an unaligned write is "values appearing elsewhere", not kernel failure. To distinguish these two cases, first write a sentinel value (such as `-777`) to the GM output area, then execute the suspicious write and dump — if the final dump covers the sentinel, the kernel ran to completion and only wrote to the wrong address.

**Layout rule**: all vector write targets must satisfy `(offset_in_elements * sizeof(T)) % 32 == 0`. When using a planar layout with pitch/column stride, **the base address of each column (or each block) must independently satisfy this condition**, otherwise some columns may happen to fall on unaligned addresses. For example, for a float `n × n` column-major planar buffer, when the column stride is `n`, `n % 8 == 0` is required; sizes such as `n = 4` should pad the column stride to 8 (padding columns do not participate in computation).

## 2. `GatherMask` Writes to the Target in Whole 256B Blocks

The target area of `GatherMask` is **written out in whole 256B (64 float) blocks**, and the actual coverage is much larger than the requested number of valid elements; the extra lanes within the block are filled with 0 or adjacent source-side content.

```cpp
// mix = [r0,i0,r1,i1,r2,i2,r3,i3], and only the 4 real parts are expected to be written into re[0..4)
GatherMask(re[0], mix, 1, false, 0, {1, 1, 8, 0}, rsvd);
// Measured re[0..16) = 1 2 3 4 0 0 0 0 0 0 0 0 0 0 0 0   ← the tail sentinel is overwritten by the whole block
```

**Consequence**: when the output of `GatherMask` points to an "offset view compactly shared with other valid data" (such as `dst[col * H]`, where `H` is the column stride), each invocation tramples the content of a whole block starting from that base address, corrupting the data of other columns.

**Correct usage**: process data in whole blocks at a time, and point the output to an **exclusive contiguous region that can be wholly overwritten**. For example, for de-interleaving a complex matrix, perform one `GatherMask` over the entire `2n²` length (once each for real and imaginary parts) to obtain two tightly arranged `n²` planar buffers. When the augmented matrix `[A|I]` is needed, put `I` in an **independent aligned buffer** instead of sharing the same pitch with `A`.

## 3. Self-Check List

- [ ] The `dst` base address of each vector instruction satisfies `(offset * sizeof(T)) % 32 == 0` (including all iterations in column-wise/block-wise loops).
- [ ] The `GatherMask` target area is exclusive and allowed to be overwritten in whole 256B blocks.
- [ ] When the layout size is not a multiple of 8 (such as `n = 4`), pad the column stride/pitch to a multiple of 32B.
- [ ] After vectorization, verify the entire pipeline on a real device with a **single-primitive micro-benchmark** (pre-filled sentinel + scalar readout interpretation) before merging into the operator kernel.

## 4. Reproduction Method

The preceding conclusions were measured on real devices by a UB primitive micro-benchmark with a single kernel and mode branch switching: the UB buffer is first pre-filled with sentinels using scalar `SetValue`, and after the primitive under test is executed, elements are dumped to GM one by one with scalar `GetValue` for readback interpretation. The control group (scalar `SetValue` only) proves that UB scalar reads and writes are themselves reliable, so the preceding differences can only come from the write semantics of vector primitives.
