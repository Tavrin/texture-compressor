# BC7 SIMD safety audit

Only this private module permits unsafe code. The rest of the crate denies
unsafe code; disabling `simd` forbids it for the complete library. No vector
or raw pointer escapes the module. No new dependency is required.

Dispatch is immutable after detection, cached in an AtomicU8 with relaxed
ordering (there is no dependent memory to publish). x86 with `std` checks
`is_x86_feature_detected!`; without `std` it uses only compile-time features.
AArch64 requires compile-time NEON, Wasm requires compile-time simd128.
Unsupported targets fall back to scalar. The optional `simd-diagnostics`
feature accepts a process environment override once; it rejects unsupported
ISAs, and can only select scalar or a supported backend. Workers share the
same selection. No global mutable override can race a running kernel.

The three unsafe expressions in the dispatch macro call target-feature
functions only after the exact feature has been established. Wasm simd128
calls are safe under its required compile-time target feature. Each of the
four backend files has four unsafe memory expressions: integer and float
load/store helpers. Their arguments/results are fully initialized fixed
arrays of exactly 4 or 8 elements. Unaligned loads/stores permit the arrays'
natural alignment. Stores use exclusive local arrays, loads use shared
borrows, and pointers are neither offset nor retained. Arithmetic intrinsics
use values only inside functions with the corresponding target feature.
There is no unchecked indexing, transmute, union, raw-pointer arithmetic,
uninitialized memory, FFI, allocator manipulation or unsafe synchronization.
Inventory: 27 source unsafe blocks, all in this directory (24 array memory
blocks, 3 checked dispatch branches). The kernel macro itself has none.
The selector tables add two loads per backend: `bytes` reads one
`&[u8; 16]` (16 bytes); x86 and Wasm `quad` read one `&[[u8; 4]; 4]`
(16 bytes) obtained from the block by `as_chunks::<4>` (bounds-checked
indexing of its four chunks), and NEON `planes` reads the whole `&Block`
(`[[u8; 4]; 16]`, exactly 64 bytes) with a de-interleaving `vld4q_u8`. Each
reads exactly the size of its fixed-array borrow, unaligned, with no offset.

Search control, candidate ordering and packing remain scalar. Mode-6 seeds (moments/PCA, palette/error and one LS refinement)
batch 4/8 blocks in texel/channel/block SoA; short image batches stage zeroed
inactive blocks and scatter only live outputs. Per-block alpha policy chooses
whether a seed is consumed. Seed selector evaluation visits all 16 texels;
integer SSE equals multiplicity-weighted representatives exactly. The LS
step uses the original distinct representatives and scalar i64/f64 arithmetic.
Its full-error evaluation is equivalent to scalar cutoffs: a cutoff can only
reject a candidate, and every improving candidate completes all selectors.
Selectors are described below. Polish vectorizes the five endpoint
choices and preserves candidate order, validity checks and fixed-error
fallback. Partition estimates batch independent subsets in SoA.

Integer products and accumulators retain i32 semantics: pixel products are
at most 65025, moment sums at most 1040400, scaled covariance expressions
at most 16646400, and weighted channel SSE at most 4161600 (weight <=4,
16 pixels). SSE totals fit u32. Floating operations retain each scalar
multiply/add/divide order with no fused, reassociated or reciprocal-estimate
intrinsics. Covariance-zero vectors may compute discarded IEEE NaNs; no
invalid float is used for a live nondegenerate seed or estimate. LS remains
scalar i64/f64. No relaxed Wasm SIMD is used.

Finite differential tests establish the explicitly recorded identity matrix,
not a proof over every possible block. AArch64 execution needs a native or
emulated runner; cross-target linting alone does not establish parity there.

Selectors put one representative in each element, 4 or 8 at a time.
Byte tables hold the texel channels (from the block), the representative
pixel indices (`Reps::ids`), the palette of each channel and the mode-6
weights. Per-element reads are byte shuffles whose index bytes other than
the lowest are 0x80 (read as zero). Palette entries are 0..=255, so the
saturating packs are exact. Unweighted lanes reproduce the scalar
projection (i32 dot product, f32 multiply then add, truncation, clamp to
0..=64). The integer projection formula matches the scalar `nearest`
entry at each of the 65 inputs for every weight table, checked at compile
time. Clamping the two neighbours repeats an edge entry at the boundaries.
Strict `<` comparisons preserve the first selector on ties. Mode-6 batches
use the same window and an arithmetic shift to decode descending ramps.
Factoring the integer endpoint out of the shift leaves rounding unchanged.
Weighted lanes scan the full palette in ascending
order with strict `<`, colour channels sharing one weight per texel. Only
the error accumulation is scalar: representatives in the original order,
the same count product, cutoff and partial selector prefix. Lanes past
`len` are computed and discarded.

The selector and polish kernels specialize observation weights at entry.
An objective with all texels visible and both weights equal to one still
uses the exhaustive selector. It can sum squared channel differences directly.
Polish omits multiplications only for unit weights or no objective, and only
without duplicate representatives (`expand == false`). Every multiplicity is
then one. Other cases retain weight multiplication. Bounds, traversal and
sums are identical.
The array helpers and feature-checked unsafe dispatch are unchanged.

Palette tables specialize to N=4/8/16 with 16 entries; entries at and
after N are never eligible for selection. Selectors run on the selected
backend (AVX2 uses eight lanes; the earlier SSE4.1 detour for unweighted
windows is removed).

HDR pair distances use f64 vectors across eight independent blocks (two per
SSE4.1 vector, four per AVX2 vector). Runtime dispatch establishes the ISA.
Each unaligned load covers a fixed array at offsets whose width fits eight;
stores target equally sized local arrays. RGB operations preserve scalar order
without fused multiply-add or horizontal reduction. Other targets use scalar.

`byte_lookup` checks SSSE3 explicitly before its target-feature kernel. Fixed
arrays permit exactly 16/8-byte input loads and a 16-byte output store. Range
fitting supplies offsets 0..7; PSHUFB itself never performs indexed memory reads.


`byte_bounds` uses baseline x86_64 SSE2 only. Its fixed `[u8; 16]` reference
permits one unaligned sixteen-byte read. The unsigned min/max reduction tree
uses registers only; extraction reads the low byte after combining every input.
There are no stores, feature-dependent dispatch or floating-point operations.

`byte_search` explicitly checks SSSE3 and uses fixed 16/7-byte arguments.
The seven bounds are copied into an eight-byte local before the eight-byte
load. All indexed lookup is register-only PSHUFB; binary-search positions
are 0..7. Used wide-range boundaries are >=1, making x > boundary-1 exact
under the signed-byte bias. The unused eighth entry never participates in a
boundary comparison. The output is a fixed sixteen-byte array.

`range_channel` explicitly checks SSSE3 and returns the packed eight-byte
fit directly. Fixed arrays permit its sixteen-byte source and packed-word
accesses and eight-byte table loads. The same exact boundary, register lookup,
and selector compaction contracts above apply. The table's unused eighth byte
never participates in a comparison. No floating-point operations are used.

`RangeEncoder` has a private field and is constructed only after an explicit
SSSE3 check. Its safe encode method may therefore reuse that immutable ISA
proof for a whole block row. Its input remains a fixed sixteen-byte array;
all range_channel memory and arithmetic contracts remain the same.

`Sse41RangeEncoder` checks SSSE3 and SSE4.1 independently before private
construction. The reduction first combines corresponding lower/upper bytes,
then zero-extends the eight results to u16 for PHMINPOSUW. Max uses the same
unsigned minimum on complemented byte maxima. Values remain 0..255, and the
minpos index bits are ignored by extracting only the low byte. All source,
table and packed-output accesses retain the same fixed-array contracts.

`Sse41RangeEncoder::encode_row` runs `peak_row_sse41` over the complete
blocks of one BC5 block row. Every source access is a bounds-checked slice of
exactly `4 * CHANNELS` bytes per source row, which the single unsafe block
reads with one unaligned 8-byte (RG8) or 16-byte (RGBA8) load; R and G are
separated with byte shuffles and the fit stays in registers (`fit_sse41`, no
memory round trip). Selector bits are read with `movq`/`pextrq` instead of a
stored array, and the bound table is padded to eight bytes so its load is
in-bounds. Output stores are safe 8-byte slice copies. The kernel is
byte-identical to the per-block gather path, which remains for partial
edge blocks and other ISAs.
