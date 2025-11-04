# Mojo Language Reference

Keynotes:
NOT RUST
NOT PYTHON
NOT C++
NOT GO

## 1. Core Language Features

### Variables & Constants
```mojo
x = 3                  # implicit local, mutable (type inferred)
var y: Int = 3         # explicit local, mutable
alias N = 1024         # compile-time constant
```

### Functions
```mojo
# def is raising by default
def might_fail(x: Int):
    if x == 0:
        raise "invalid input"

# fn must opt-in with `raises`
fn safe_use() raises -> None:
    try:
        might_fail(0)
    except e:
        print("Error:", e)

# Named results (out) vs -> return
fn incr(a: Int) -> Int:
    return a + 1

fn incr(a: Int, out b: Int):
    b = a + 1  # equivalent
```

### Error Handling: def vs fn

- `def` functions raise by default (Python compatibility)
- `fn` functions must declare `raises` explicitly
- Calling a `def` from `fn` requires `raises` or `try/except`

This is why stdlib buffer functions declare `raises` - they may call Python-style code.

### Lifecycle & Ownership

# Mojo Ownership & Argument Conventions - Technical Reference

## Core Ownership Rules

1. Each value has exactly one owner
2. Value destroyed when owner's lifetime ends
3. Lifetime extended if references exist

**Variables own values. Structs own fields. References access values owned elsewhere.**

Reference bindings: `ref value_ref = list[0]`

---

## Argument Conventions

| Convention | Ownership | Mutability | Description |
|------------|-----------|------------|-------------|
| `read` | Callee borrows | Immutable | Immutable reference (default) |
| `mut` | Callee borrows | Mutable | Mutable reference |
| `var` | Callee owns | Mutable | Ownership transfer or copy |
| `ref` | Callee borrows | Parametric | Generalized read/mut (advanced) |
| `out` | Special | N/A | Uninitialized → must initialize before return |
| `deinit` | Special | N/A | Initialized → uninitialized at return |

---

## `read` (Default)

- Immutable reference, no copy
- `@register_passable` types (Int, Float, SIMD) pass in registers, not by indirection
- No default values allowed for any convention except read

## `mut`

- Mutable reference, changes visible to caller
- Caller must pass mutable variable
- Cannot form mutable ref from immutable ref
- **Exclusivity enforced**: No other references (mutable or immutable) to same value allowed
- Exclusivity not enforced for register-passable trivial types (they copy)
- No default values allowed

## `var` with `^` Transfer Sigil

**Three transfer modes:**

1. **With `^`**: Ends caller variable lifetime, transfers ownership
2. **Without `^`**: Copies value (requires `__copyinit__()`), caller retains ownership
3. **Rvalue**: Direct transfer of newly-created values (no variable owns it)

**Destruction**: `var` value destroyed at function exit unless transferred elsewhere (e.g., `list.append(name^)`)

---

## Transfer Implementation

Ownership transfer ≠ guaranteed move operation. Three mechanisms:

1. `__moveinit__()` if implemented
2. `__copyinit__()` then destroy original if no `__moveinit__()`
3. Optimization: ownership update without constructor invocation

**Requirement**: Type must have `__copyinit__()` for `var` without `^`

---

## Key Constraints

- Cannot pass same value as both `mut` and any other reference (exclusivity)
- Cannot use variable after `^` transfer (compile error)
- `mut` arguments must receive mutable variables
- Lifetime checker prevents use-after-free, double-free, memory leaks

# Mojo UnsafePointer Reference

## Lifecycle States
```
Uninitialized → Null (addr 0) → Allocated → Initialized → Dangling
```

## Initialization

**Cannot use `ptr[] =` on uninitialized memory** (calls lifecycle methods on non-existent pointee)

```mojo
ptr = UnsafePointer[Int].alloc(1)
ptr.init_pointee_copy(value)           # Copy
ptr.init_pointee_move(value^)          # Move (^ needed unless trivial/owned)
ptr = UnsafePointer(to=stack_value)    # No alloc, points to existing
```

## Origin Tracking

- Default: `MutableAnyOrigin` (untracked)
- `UnsafePointer(to=value)` inherits value's origin
- **When exposing pointers from structs**, propagate origin:

```mojo
fn unsafe_ptr(ref self) -> UnsafePointer[T,
    mut = Origin(origin_of(self)).mut,
    origin = origin_of(self)]:
    return self.data.unsafe_origin_cast[origin_of(self)]()
```

## Cleanup & Destruction

| Method | Action | Leaves Memory |
|--------|--------|---------------|
| `take_pointee()` | Consuming move | Uninitialized |
| `destroy_pointee()` | Calls destructor | Uninitialized |
| `move_pointee_into(dst)` | Move src→dst | src uninitialized, dst assumes uninitialized |
| `free()` | Deallocate | **No destructors called** |

## Foreign Interop

**Python:**
```mojo
ptr = py_obj.ctypes.data.unsafe_get_as_pointer[DType.int64]()
```

**C/C++ Interop:**
```mojo
ptr = external_call["c_func", UnsafePointer[Int]]()
```

**Your responsibility:** ownership, data format, byte order

## SIMD Operations

Provides high-performance SIMD primitives and abstractions for vectorized computation in Mojo. It enables efficient data-parallel operations by leveraging hardware vector processing units across different architectures.

Key Features:

    Architecture-agnostic SIMD abstractions with automatic hardware detection
    Optimized vector operations for common numerical computations
    Explicit control over vectorization strategies and memory layouts
    Zero-cost abstractions that compile to efficient machine code
    Support for different vector widths and element types

Primary Components:

    Vector types: Strongly-typed vector containers with element-wise operations
    SIMD intrinsics: Low-level access to hardware SIMD instructions
    Vectorized algorithms: Common algorithms optimized for SIMD execution
    Memory utilities: Aligned memory allocation and vector load/store operations

Performance Considerations:

    Vector width selection should match target hardware capabilities
    Memory alignment affects load/store performance
    Data layout transformations may be necessary for optimal vectorization

Integration: This module is designed to work seamlessly with other Mojo numerical computing components, including tensor operations, linear algebra routines, and domain-specific libraries for machine learning and scientific computing.


```mojo
# Strided: extract every Nth element (e.g., R from RGB with stride=3)
vals = ptr.offset(i).strided_load[width=8](stride)
ptr.offset(i).strided_store[width=8](vals, stride)

# Gather/scatter: load/store from vector of offsets
vals = ptr.gather[width=8](offsets)
ptr.scatter[width=8](vals, offsets)
```

## Data Conversion

```mojo
new_ptr = ptr.bitcast[NewType]()        # Same address, new type
swapped = byte_swap(ui32_ptr[i])        # Little ↔ big endian
```

## Safety Notes

- No bounds checking on arithmetic
- Nullable by default
- Manual memory management
- Origin system adds safety but has escape hatches (`unsafe_origin_cast`)
- Freeing same memory twice = UB
- Double-check: who allocates, who frees

```mojo
fn __init__(out self, args)
fn __del__(deinit self)
fn __copyinit__(out self, existing: Self)
fn __moveinit__(out self, deinit existing: Self)

@fieldwise_init
struct MyType(Copyable, Movable, ImplicitlyCopyable)

@register_passable("trivial")
struct TrivialType

fn read_only(val: Int)
fn mutable(mut val: Int)
fn take_ownership(var val: Int)
transfer(val^)

fn with_origin[origin: Origin](ref [origin] data: Type) -> ref [origin] Type
origin_of(value) | origin_of(a, b)

ref item_ref = list[0]
item_ref += 1
```

### Operators
```mojo
fn __pos/neg/invert__(self) -> Self
fn __add/radd/iadd__(self|mut self, rhs: Self) -> Self|void
fn __eq/ne/lt/le/gt/ge__(self, other: Self) -> Bool
result = simd1.eq/ne/lt/le/gt/ge(simd2)
fn __getitem__(self, idx: Int) -> T
fn __setitem__(mut self, idx: Int, val: T)
```

### Parameters
```mojo
fn foo[count: Int](msg: String)
fn foo[dtype: DType, //, value: Scalar[dtype]]()
fn foo[*values: Int]()
fn foo[a: Int = 3, msg: String = "default"]()
fn func(vec: SIMD) | func(v: SIMD[DType.f32, _])

alias Float16 = SIMD[DType.f16, 1]
alias TwoFloats[dtype: DType] = SIMD[dtype, 2]

@parameter
for i in range(count):
    pass
```

### Structs & Traits
```mojo
@fieldwise_init
struct MyStruct(Copyable, Movable):
    var field1: Int
    var field2: String

    fn method(self) -> Result
    fn mutating(mut self)

    @staticmethod
    fn static_method(args)

    fn __init__(out self, args)
    fn __del__(deinit self)
    fn __getitem/setitem/len/str/repr__(self)
    fn write_to(self, mut writer: Writer)

trait MyTrait:
    fn required_method(self)
    fn default_method(self)
    alias AssociatedType: Constraint

struct MyStruct(MyTrait):
    alias AssociatedType = ConcreteType
    fn required_method(self)

fn generic[T: MyTrait](value: T)
fn generic(value: Some[MyTrait])

alias Combined = Trait1 & Trait2
fn func[T: Trait1 & Trait2](val: T)
fn method[U: Writable & Movable, //](self: Container[U])

# Common Traits
Copyable, ImplicitlyCopyable, Movable, Defaultable, Sized
Intable, IntableRaising, Stringable, StringableRaising
Representable, Writable, Writer, Boolable, Hashable
KeyElement, Comparable, EqualityComparable
Absable, Powable, Roundable, AnyType, PathLike, Indexer
```

## 2. Data Types

### Numeric Types
```mojo
Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Int, UInt
Float16, Float32, Float64

vec = SIMD[DType.f32, 4](1.0, 2.0, 3.0, 4.0)
result = vec1 + vec2 | vec * scalar
result = Float32(int_value) | simd1.cast[DType.i32]()

# Literals
0xFF, 0o77, 0b1010
3.14, 1.2e9
```

### Complex Numbers
```mojo
c = ComplexSIMD[dtype, size](re, im)
c = ComplexSIMD(*, from_interleaved: SIMD)
c = ComplexSIMD(*, from_deinterleaved: SIMD)

c.fma(b, c) | squared_add(c) | norm() | squared_norm() | conj()
abs(c)
```

### Strings
```mojo
s = "Hello" + " World"
s *= 3
if "sub" in s: pass
char = s[0]
substring = s[start:end:step]

alias CONST = "compile time"
alias MULTI = """multiline"""

# String Methods
String() | String(capacity=1024) | String(unsafe_uninit_length=n)
String(bytes=span) | String(unsafe_from_utf8_ptr=ptr)

str.capacity() | byte_length()
len(str.codepoints())
str.unsafe_ptr() | unsafe_ptr_mut(capacity) | unsafe_cstr_ptr() | as_bytes()
str.reserve(capacity) | resize(length, fill_byte) | resize(unsafe_uninit_length=n)

str += other
str.join(list) | split(sep) | strip() | lower() | upper()
str.replace(old, new) | find(substr, start) | count(substr)
str.startswith(prefix, start, end) | format(*args)

atol(str, base=10), atof(str), chr(codepoint), ord(str)

# StringSlice
slice = str.as_string_slice()
slice.codepoints() | codepoint_slices()
slice[idx] | slice[start:end]

slice = StringSlice("literal")
slice = StringSlice(*, unsafe_from_utf8: Span[UInt8])
slice = StringSlice(*, from_utf8: Span[UInt8])
slice = StringSlice(*, ptr: UnsafePointer[UInt8], length: Int)

slice[0:5]
slice.byte_length() | char_length() | is_codepoint_boundary(index)
slice.split(sep) | strip() | codepoints() | as_bytes()

# Codepoint
cp = Codepoint.from_u32(val) | ord("a") | Codepoint(unsafe_unchecked_codepoint=val)
cp.to_u32() | utf8_byte_length() | unsafe_write_utf8[optimize_ascii=True](ptr)
Codepoint.unsafe_decode_utf8_codepoint(span)
cp.is_ascii() | is_ascii_digit() | is_ascii_upper() | is_ascii_lower()
cp.is_python_space() | is_posix_space()
```

### Collections
```mojo
# List
list = List[Int]() | List[Int](capacity=1024) | List[Int](length=10, fill=0) | [1, 2, 3]
list.append(4) | insert(idx, val) | pop() | pop(idx)
list.reserve(capacity) | resize(new_size, value) | resize(unsafe_uninit_length=n)
list.unsafe_get(idx) | unsafe_set(idx, val) | unsafe_ptr()
for ref item in list: item += 1

# Dict
dict = Dict[String, Int]() | Dict[String, Int](power_of_two_initial_capacity=1024)
dict = {"key": value}
dict[key] = value
dict.get(key) | get(key, default)
dict.pop(key) | pop(key, default)
dict.keys() | values() | items() | update(other)
dict | other

# Set
set = Set[Int](1, 2, 3) | {1, 2, 3}
set.add(val) | remove(val) | discard(val) | pop()
val in set
set1 | set2  # union
set1 & set2  # intersection
set1 - set2  # difference
set1 ^ set2  # symmetric difference
set1 < set2 | set1 <= set2  # subset

# Deque
deque = Deque[Int](capacity=64) | Deque[Int](maxlen=100)
deque.append(val) | appendleft(val) | pop() | popleft() | insert(idx, val)
deque[idx]
deque.rotate(n)

# Counter
counter = Counter[String]("a", "a", "b")
counter[key]
counter.most_common(n) | total()
counter1 + counter2
counter1 - counter2
counter1 & counter2
counter1 | counter2

# LinkedList
list = LinkedList[Int](1, 2, 3)
list.append(val) | prepend(val) | pop() | pop(idx)
list[idx]
list.reverse() | insert(idx, val)

# InlineArray
arr = InlineArray[Int, 3](1, 2, 3)
arr = InlineArray[Int, 5](fill=42)
arr = InlineArray[Int, 10](uninitialized=True)
arr.unsafe_get(idx) | unsafe_ptr()

# BitSet
bs = BitSet[128]()
bs.set(idx) | clear(idx) | toggle(idx) | test(idx)
len(bs)
bs.union(other) | intersection(other) | difference(other)

# Optional
opt = Optional(value) | Optional[Int](None)
opt.value() | unsafe_value() | take() | unsafe_take() | or_else(default)
if opt: pass

# Interval
interval = Interval(start, end)
interval.overlaps(other) | union(other) | intersection(other)
val in interval

tree = IntervalTree[Int, String]()
tree.insert((start, end), data)
tree.search((start, end))
```

### Comprehensions
```mojo
var nums = [1, 2, 3, 4]
var evens = [n for n in nums if n % 2 == 0]
```

### Slicing
```mojo
slice(end) | slice(start, end) | slice(start, end, step)
Slice(Optional[Int], Optional[Int], Optional[Int])
slice_obj.indices(length)
```

## 3. Control Flow

### Loops
```mojo
for i in range(3):
    print(i)
else:
    print("finished")  # runs if loop wasn't broken

# Note: match/switch is not supported yet
```

### Bool Operations
```mojo
all(list) | any(list)
all(simd_vector) | any(simd_vector)
```

## 4. Pointers & Memory

### Pointers
```mojo
ptr = UnsafePointer[Int].alloc(count)
ptr.init_pointee_copy(value) | init_pointee_move(value^)
value = ptr[], ptr[] = new_value, ptr[3] = value
ptr.destroy_pointee()
ptr.free()

offset_ptr = ptr + 2, ptr += 1
values = ptr.load[width]() | strided_load[width](stride)
ptr.store(values) | strided_store[width](values, stride)
values = ptr.gather(offsets)
ptr.scatter(values, offsets)
new_ptr = ptr.bitcast[NewType]()

ptr = OwnedPointer(value), value = ptr[]
shared = ArcPointer(value), copy = shared
ptr = Pointer(to=value)
```

### When to Use Pointers vs Buffers

**UnsafePointer** - Low-level escape hatch:
- C/FFI interop, manual SIMD operations
- YOU manage: bounds, origin tracking, shape
- Stdlib functions DON'T accept raw pointers

**NDBuffer** - Type-safe array abstraction:
- Working with Mojo stdlib (algorithm.sum, math ops)
- Encodes: dtype, rank, shape, origin at compile-time
- Enables optimizer to vectorize/parallelize safely

Example - use NDBuffer for stdlib APIs:
```mojo
fn compute[size: Int](buf: NDBuffer[DType.float32, 1, _, size]) raises:
    result = sum(buf)  # Works - type-safe, shape known
```

# NDBuffer Reference

**N-dimensional buffer with parameterized rank, static dimensions, and DType. Does not own its underlying pointer.**

## Core Parameters
- `dtype: DType` - Element type
- `rank: Int` - Buffer dimensionality
- `origin: Origin[mut]` - Memory origin tracking
- `mut: Bool` - Mutability (inferred)
- `shape: DimList` - Static dimensions (if known)
- `strides: DimList` - Memory strides (if known)
- `address_space: AddressSpace` - Memory space (default: GENERIC)
- `alignment2: Int` - Address alignment preference
- `exclusive: Bool` - Exclusive memory access guarantee

## Fields
- `data: UnsafePointer[Scalar[dtype], ...]` - Underlying pointer (not owned)
- `dynamic_shape: IndexList[rank, ...]` - Runtime shape values
- `dynamic_stride: IndexList[rank, ...]` - Runtime stride values

## Construction

```mojo
# Static shape/stride (requires known rank, shape, dtype)
__init__(ptr: UnsafePointer) -> Self
__init__(span: Span) -> Self

# Dynamic shape
__init__(ptr, dynamic_shape: IndexList[rank]) -> Self
__init__(ptr, dynamic_shape: DimList) -> Self

# Dynamic shape + stride
__init__(ptr, dynamic_shape, dynamic_stride: IndexList[rank]) -> Self

# Stack allocation
static stack_allocation[alignment: Int]() -> Self
```

### 2D Usage Examples

**Static dimensions at compile-time:**
```mojo
alias M = 4
alias K = 8
var ptr = UnsafePointer[Int8].alloc(M * K)
var matrix = NDBuffer[DType.int8, 2, _, DimList(M, K)](ptr)
```

**Dynamic dimensions (most common pattern):**
```mojo
fn matmul[M: Int, K: Int, N: Int](
    A: NDBuffer[DType.int8, 2],
    B: NDBuffer[DType.int8, 2],
) raises:
    var a_ptr = UnsafePointer[Int8].alloc(M * K)
    var b_ptr = UnsafePointer[Int8].alloc(K * N)

    var A = NDBuffer[DType.int8, 2](a_ptr, IndexList[2](M, K))
    var B = NDBuffer[DType.int8, 2](b_ptr, IndexList[2](K, N))

    var element = A[2, 3]  # Row 2, column 3
```

**Key distinction:**
- `DimList(M, K)` in type parameter → compile-time static shape, constructor takes just pointer
- `IndexList[2](M, K)` in constructor → runtime shape specification, more flexible

**1D vs 2D patterns:**
```mojo
var vec = NDBuffer[DType.float32, 1, _, 1024](ptr)           # 1D static
var mat = NDBuffer[DType.int8, 2](ptr, IndexList[2](M, K))   # 2D dynamic
```

## Element Access

```mojo
__getitem__(self, *idx: Int) -> Scalar[dtype]
__getitem__(self, idx: IndexList[rank]) -> Scalar[dtype]

__setitem__(self, idx: IndexList[rank], val: Scalar[dtype])
__setitem__(self, *idx: Int, *, val: Scalar[dtype])
```

## SIMD Operations

**Constraint: Buffer must be contiguous or width=1**

```mojo
load[width: Int = 1, alignment: Int](self, *idx: Int) -> SIMD[dtype, width]
# Overloads: IndexList, StaticTuple, VariadicList

store[width: Int = 1, alignment: Int](self, idx: IndexList[rank], val: SIMD[dtype, width])
# Overload: StaticTuple
```

## Shape/Stride Queries

```mojo
get_rank() -> Int
get_shape() -> IndexList[rank]
get_strides() -> IndexList[rank]
dim[index: Int]() -> Int  # or dim(index: Int)
stride[index: Int]() -> Int  # or stride(index: Int)
__len__() -> Int  # alias: num_elements(), size()
is_contiguous() -> Bool
bytecount() -> Int
```

## Memory Operations

```mojo
zero(self)  # Requires contiguous buffer
fill(self, val: Scalar[dtype])  # Vectorized by native SIMD width
tofile(self, path: Path)
prefetch[params: PrefetchOptions](self, *idx: Int)
```

## Transformations

```mojo
flatten() -> NDBuffer[dtype, 1, ...]  # Requires contiguous
tile[*tile_sizes: Dim](tile_coords: IndexList[rank]) -> NDBuffer[...]
get_nd_index(idx: Int) -> IndexList[rank]  # Flat to ND index
make_dims_unknown() -> NDBuffer[dtype, rank, origin, ...]  # Erase static shape
```

## Origin/Mutability Casting

```mojo
get_immutable() -> NDBuffer[..., mut=False, ...]
as_any_origin() -> NDBuffer[..., MutableAnyOrigin, ...]  # Requires mut=True
as_any_origin() -> NDBuffer[..., ImmutableAnyOrigin, ...]  # Immutable variant
```

**⚠️ AnyOrigin disables ASAP destruction - prefer concrete origins**

## Key Traits
`Copyable, Movable, Stringable, Writable, Defaultable` (all trivial)

### Buffers
```mojo
buf = NDBuffer[DType.f32, 2, origin](ptr, shape)
buf.load[width=4, alignment=16](idx)
buf.store[width=4, alignment=16](idx, val)
buf.tile[tile_sizes](tile_coords)
buf.is_contiguous() | flatten()
buf = NDBuffer.stack_allocation[alignment=16]()

partial_simd_load[dtype, width](ptr, lbound, rbound, pad_value)
partial_simd_store[dtype, width](ptr, lbound, rbound, data)
```

### Memory Operations
```mojo
parallel_memcpy[dtype](dest, src, count, count_per_task, num_tasks)
buf.zero() | fill(value) | tofile(path)
```

## 5. SIMD & Vectorization

### SIMD Operations
```mojo
vectorize[func, simd_width, unroll_factor=2, size=1024]()
vectorize[func, simd_width](size)

@parameter
fn closure[width: Int](i: Int):
    ptr.store[width=width](i, value)

bit_reverse(val)
count_leading_zeros(val), count_trailing_zeros(val)
pop_count(val)
rotate_bits_left[shift](x)

next_power_of_two(val), prev_power_of_two(val)
log2_ceil(val), log2_floor(val)
```

### Parallelization
```mojo
parallelize[func](num_work_items, num_workers)
elementwise[func, simd_width, target="gpu"](shape, device_context)
tile[workgroup_fn, tile_sizes](offset, upperbound)
tile[workgroup_fn, sizes_x, sizes_y](off_x, off_y, bound_x, bound_y)
```

## 6. Low-Level GPU Programming

### Thread Hierarchy
```mojo
thread_idx.x|y|z, block_idx.x|y|z, block_dim.x|y|z, grid_dim.x|y|z
global_idx.x|y|z, cluster_idx.x|y|z, cluster_dim.x|y|z
block_id_in_cluster.x|y|z, block_rank_in_cluster()
lane_id(), warp_id(), sm_id()
```

### Memory Operations
```mojo
val = load[
    dtype, width=1, read_only=False, prefetch_size=None,
    cache_policy=ALWAYS|GLOBAL|STREAMING|VOLATILE|LAST_USE|
                 WRITE_BACK|WRITE_THROUGH|WORKGROUP,
    eviction_policy=EVICT_FIRST|EVICT_LAST|EVICT_NORMAL|NO_ALLOCATE,
    alignment
](ptr)

val = load_relaxed[dtype](ptr, scope=THREAD|WARP|BLOCK|CLUSTER|GPU|SYSTEM)
val = load_acquire[dtype](ptr, scope)
val = load_volatile[dtype](ptr)

store_relaxed[dtype](ptr, value, scope)
store_release[dtype](ptr, value, scope)
store_volatile[dtype](ptr, value)
```

### Async Copy
```mojo
async_copy[
    dtype, size, fill=None, bypass_L1_16B=True,
    l2_prefetch=None, eviction_policy
](src_global, dst_shared, src_size, predicate=False)

async_copy_commit_group()
async_copy_wait_group(n)
async_copy_wait_all()
```

### Synchronization
```mojo
barrier()
syncwarp(mask=-1)
named_barrier[num_threads](id=0)
named_barrier_arrive[num_threads](id=0)

mbarrier_init[type](shared_mem, num_threads)
state = mbarrier_arrive[type](shared_mem)
mbarrier_arrive_expect_tx_shared[type](addr, tx_count)
state = mbarrier_arrive_expect_tx_relaxed[type, scope=BLOCK, space=BLOCK](
    addr, tx_count
)
ok = mbarrier_test_wait[type](shared_mem, state)
mbarrier_try_wait_parity_shared[type](addr, phase, ticks)
async_copy_arrive[type, address_space](address)

cluster_arrive() | cluster_arrive_relaxed()
cluster_wait() | cluster_sync() | cluster_sync_relaxed()
cluster_sync_acquire() | cluster_sync_release()

# AMD-specific
s_waitcnt[vmcnt, expcnt, lgkmcnt]()
s_waitcnt_barrier[...]()
schedule_barrier(mask=NONE|ALL_ALU|VALU|SALU|MFMA|ALL_VMEM|VMEM_READ|VMEM_WRITE|ALL_DS|DS_READ|DS_WRITE|TRANS)
schedule_group_barrier(mask, size, sync_id)

launch_dependent_grids()
wait_on_dependent_grids()

threadfence[scope=GPU]()
```

### Warp Operations
```mojo
val = shuffle_idx[dtype, simd_width](val, offset)
val = shuffle_idx[dtype, simd_width](mask, val, offset)
val = shuffle_up/down/xor[dtype, simd_width](val, offset)

scalar = sum(val) | max(val) | min(val)
val = broadcast[dtype, width](val)

val = lane_group_sum/max/min[dtype, width, num_lanes, stride=1](val)
val = lane_group_sum_and_broadcast[dtype, width, num_lanes, stride=1](val)
val = lane_group_max_and_broadcast[dtype, width, num_lanes, stride=1](val)
val = lane_group_reduce[dtype, width, shuffle, func, num_lanes, stride=1](val)
val = prefix_sum[dtype, intermediate_type=dtype, output_type=dtype, exclusive=False](x)

mask = vote[ret_type](val)
```

### Block Operations
```mojo
val = sum/max/min[dtype, width, block_size, broadcast=True](val)
val = broadcast[dtype, width, block_size](val, src_thread=0)
val = prefix_sum[dtype, block_size, exclusive=False](val)
```

### Tensor Core MMA
```mojo
mma[block_size=1](mut d: SIMD, a: SIMD, b: SIMD, c: SIMD)

load_matrix_a[m=16, n=8, k=8](ptr, tile_row, tile_col, ldm)
load_matrix_b[m=16, n=8, k=8](ptr, tile_row, tile_col, ldm)
store_matrix_d[dtype, m, n, k](ptr, d: SIMD[dtype,4], tile_row, tile_col, ldm)

ld_matrix[dtype, simd_width, transpose=False](ptr)
st_matrix[dtype, simd_width, transpose=False](ptr, d)
```

### AMD Buffer
```mojo
buf = AMDBufferResource.__init__[dtype](gds_ptr, num_records)
val = buf.load[dtype, width, cache_policy](vector_offset, scalar_offset=0)
buf.store[dtype, width, cache_policy](vector_offset, val, scalar_offset=0)
buf.load_to_lds[dtype, width, cache_policy](vector_offset, shared_ptr, scalar_offset=0)
```

### CPU Intrinsics
```mojo
init_intel_amx()
tile = __tile[rows, cols, dtype]()

result = dot_i8_to_i32_x86[width](src, a, b)
result = dot_i8_to_i32_saturated_x86[width](src, a, b)
result = dot_i8_to_i32_AVX2[width](src, a, b)
result = dot_i16_to_i32_x86[width](src, a, b)
result = dot_i16_to_i32_AVX2[width](src, a, b)

fma16/fma32/fma64/mac16(gpr)
ldx/ldy/ldz/stx/sty/stz/extrx/extry(gpr)
```

### GPU Intrinsics
```mojo
val = byte_permute(a, b, c) | lop[lut](a, b, c) | mulhi(a, b) | mulwide(a, b)
val = permlane_shuffle[dtype, simd_width, stride](val)
val = permlane_swap[dtype, stride](val1, val2)
val = ds_read_tr16_b64[dtype](shared_ptr)
warpgroup_reg_alloc[count]() | warpgroup_reg_dealloc[count]()
```

## 7. Layout Programming

### Layout
```mojo
from layout import Layout
from layout.layout_tensor import LayoutTensor, LayoutTensorIter, ThreadScope
from layout.runtime_layout import RuntimeLayout, make_layout, coalesce
from layout.runtime_tuple import RuntimeTuple
from layout.swizzle import Swizzle, ComposedLayout, make_swizzle

# Mojo Layout
layout = Layout.row_major(rows, cols) | col_major(rows, cols)
layout = Layout(shape_tuple, stride_tuple)
layout = tile_to_shape(tile_layout, final_shape)
layout = blocked_product(tile, tiler)
layout = make_ordered_layout(shape, order)

idx = layout(coords)
coords = layout.idx2crd(idx)
size = layout.size(), cosize = layout.cosize(), rank = layout.rank()

# Runtime Layout
layout = RuntimeLayout[layout, element_type, linear_idx_type]()
layout = RuntimeLayout[layout, ...](shape, stride)
layout = row_major/col_major[rank](shape)

idx = layout(i) | layout[t](idx_tuple)
coords = layout.idx2crd[t](idx)
size = layout.size(), dim = layout.dim(i)
casted = layout.cast[dtype]()
sub = layout.sublayout[i]()
coalesced = coalesce[l, keep_rank](layout)
combined = make_layout[l1, l2](a, b)

# Swizzle
swizzle = Swizzle(bits, base, shift)
result = swizzle(index | offset)
swizzle = make_swizzle[num_rows, row_size, access_size]()
swizzle = make_swizzle[dtype, mode]()
swizzle = make_ldmatrix_swizzle[dtype, row_size, log2_vector_width]()

composed = ComposedLayout[LayoutA, LayoutB, offset](layout_a, layout_b)
result = composed(idx, offset_val)
```

### LayoutTensor
```mojo
iter = LayoutTensorIter[mut, dtype, layout, origin](
    ptr, bound, stride|runtime_layout, offset=0
)
tensor = iter[self] | get()
next_iter = iter.next(steps) | next_unsafe(steps)
iter += steps
reshaped = iter.reshape[dst_layout]()
casted = iter.bitcast[new_type]()

# ThreadScope
ThreadScope.BLOCK | WARP

# Memory Copy Operations
copy_dram_to_local[
    src_thread_layout, num_threads, thread_scope,
    block_dim_count, cache_policy
](dst, src, src_base, offset|bounds)

copy_dram_to_sram[
    src_thread_layout, dst_thread_layout, swizzle,
    num_threads, thread_scope, block_dim_count
](dst, src)

copy_dram_to_sram_async[
    src_thread_layout, dst_thread_layout, swizzle,
    fill, eviction_policy, num_threads, block_dim_count
](dst, src)

copy_local_to_dram[
    dst_thread_layout, num_threads, thread_scope, block_dim_count
](dst, src|dst_base)

copy_local_to_local(dst, src)

copy_local_to_shared[
    thread_layout, swizzle, num_threads,
    thread_scope, block_dim_count, row_major
](dst, src)

copy_sram_to_dram[
    thread_layout, swizzle, num_threads, block_dim_count, binary_op
](dst, src)

copy_sram_to_local[src_warp_layout, axis](dst, src)

cp_async_k_major[dtype, eviction_policy](dst, src)
cp_async_mn_major[dtype, eviction_policy](dst, src)

# Math Operations
result = sum/max[axis](inp, outp)
result = sum/max[axis](inp)
result = max[dtype, layout](x, y)
scalar = mean(src)
mean[reduce_axis](src, dst)
scalar = variance(src, correction=1)
outer_product_acc(res, lhs, rhs)

# Mojo LayoutTensor
storage = InlineArray[Float32, size](uninitialized=True)
tensor = LayoutTensor[DType.f32, layout](storage)

dev_buf = ctx.enqueue_create_buffer[dtype](size)
tensor = LayoutTensor[dtype, layout](dev_buf)

tile = LayoutTensor[
    dtype, layout, MutableAnyOrigin,
    address_space=AddressSpace.SHARED
].stack_allocation()

element = tensor[x, y][0]
elements = tensor.load[width](x, y)
tensor.store(x, y, values)

tile = tensor.tile[tile_h, tile_w](tile_row, tile_col)
iter = tensor.tiled_iterator[tile_h, tile_w, axis=1](row, col)
tile = iter[]
iter += 1

v_tensor = tensor.vectorize[1, simd_width]()
fragment = tensor.distribute[thread_layout](thread_id)
dst.copy_from(src)
shared.copy_from_async(global)
async_copy_wait_all()
```

### Tensor Core
```mojo
from layout.tensor_core import TensorCore, TiledTensorCore
from layout.tensor_core import get_mma_shape, get_fragment_size

tc = TensorCore[out_type, in_type, shape, transpose_b]()
a_frag = tc.load_a[swizzle](a|warp_tile, fragments, mma_tile_coord_k)
b_frag = tc.load_b[swizzle](
    b|warp_tile, fragments,
    mma_tile_coord_k|scales, warp_tile_coord_n|mma_tile_coord_k
)
c_frag = tc.load_c(c)
d = tc.mma_op(a, b, c) | tc.mma(a_frag, b_frag, c_frag)
tc.store_d(d_dst, d_src)

shapes = TensorCore.get_shapes[out_type, in_type]()
shape = get_mma_shape[input_type, accum_type, shape_id]()
frag_size = get_fragment_size[mma_shape]()

TiledTensorCore[
    out_type, in_type, shape, group_size, transpose_b
].mma[swap_a_b](a, b, c)
```

### Pipeline State
```mojo
from layout.tma_async import PipelineState, SharedMemBarrier

state = PipelineState[num_stages]()
state = PipelineState[num_stages](index, phase, count)
idx = state.index(), phase = state.phase()
state.step()
next_state = state.next()

barrier = SharedMemBarrier()
barrier.init(num_threads)
barrier.expect_bytes(bytes)
barrier.arrive_and_expect_bytes(bytes, cta_id, pred)
barrier.wait(phase) | wait_acquire[scope](phase)
barrier.arrive() | arrive_cluster(cta_id, count)
```

### RuntimeTuple
```mojo
t = RuntimeTuple[S, element_type]()
t = RuntimeTuple[S, element_type](*values | index_list)

elem = t[i], t[i] = val
scalar = t.get_int(), i = int(t)

concatenated = t.concat[R](rhs)
flat = t.flatten()
casted = t.cast[dtype]()

prod = product[t](tuple)
prefix = prefix_product[t](tuple)

idx = crd2idx[crd_t, shape_t, stride_t, out_type](crd, shape, stride)
coords = idx2crd[idx_t, shape_t, stride_t](idx, shape, stride|shape)
result = shape_div[a_t, b_t](a, b)

tuple = IntTuple(1, 2, 3) | IntTuple(IntTuple(2, 2), IntTuple(3, 3))
```

### DimList
```mojo
dims = DimList(2, 4, 8)
dims = DimList(Dim(), Dim(4), Dim())
dims = DimList.create_unknown[rank]()

dims.product[length]() | product[start, end]()
dims.all_known[length]() | contains[length](value)
dims.into_index_list[rank]()

d = Dim(x) | Dim(x, y) | Dim(x, y, z) | Dim((x, y, z))
d.x() | y() | z()
d[0] | [1] | [2]
```

## 8. Reductions

```mojo
reduce[map_fn, reduce_fn, reduce_axis](src, dst, init)
reduce_boolean[reduce_fn, continue_fn](src, init)
sum[dtype, input_fn, output_fn](input_shape, reduce_dim, context)
mean[dtype, input_fn, output_fn](input_shape, reduce_dim, output_shape, context)
```

## 9. File System & OS

### Path Operations
```mojo
from os.path import (
    join, basename, dirname, split, splitroot, split_extension,
    exists, isdir, isfile, islink, lexists, is_absolute,
    expanduser, expandvars, realpath, getsize
)

path = join("/a", "b", "c")
name = basename("/path/file.txt")
dir = dirname("/path/file.txt")
head, tail = split("/path/file.txt")
drive, root, tail = splitroot("C:/path/file")
root, ext = split_extension("file.tar.gz")

home = expanduser("~/docs")
exp = expandvars("$HOME/${USER}")
real = realpath("/path/../symlink")
size = getsize("/path/file")

exists(path), isdir(path), isfile(path), islink(path)
lexists(path), is_absolute(path)
```

### File Operations
```mojo
from os import (
    listdir, mkdir, makedirs, rmdir, removedirs, remove, unlink,
    stat, lstat, getuid, isatty
)

entries = listdir("/dir")
mkdir("/dir", mode=0o755)
makedirs("/deep/nested/dir", mode=0o755, exist_ok=True)
rmdir("/empty/dir")
removedirs("/empty/parent/child")
remove("/file")
unlink("/file")

info = stat("/path")  # Follow symlinks
linfo = lstat("/symlink")  # Don't follow

struct stat_result:
    st_mode: Int, st_ino: Int, st_dev: Int, st_nlink: Int
    st_uid: Int, st_gid: Int, st_size: Int
    st_atimespec: _CTimeSpec, st_mtimespec: _CTimeSpec
    st_ctimespec: _CTimeSpec, st_birthtimespec: _CTimeSpec
    st_blocks: Int, st_blksize: Int, st_rdev: Int, st_flags: Int

uid = getuid()  # Linux/macOS
is_tty = isatty(fd: Int)

# File type checks
from stat import S_ISREG, S_ISDIR, S_ISCHR, S_ISBLK, S_ISFIFO, S_ISLNK, S_ISSOCK
from stat import S_IFMT, S_IFREG, S_IFDIR, S_IFCHR, S_IFBLK, S_IFIFO, S_IFLNK, S_IFSOCK

S_ISREG(info.st_mode)  # Regular file
S_ISDIR(info.st_mode)  # Directory
```

### Path Object
```mojo
from pathlib import Path, cwd

p = Path() | Path("/abs") | Path("rel")
sub = p / "dir" / "file"
p /= "dir"
if p == Path("/same") or p == "/same": pass

p.exists(), p.is_dir(), p.is_file()
s = p.stat(), p.lstat()
txt = p.read_text()
bytes = p.read_bytes()
p.write_text("text"), p.write_bytes(span)

name = p.name()  # basename
ext = p.suffix()  # extension
parts = p.parts()  # List[StringSlice]
joined = p.joinpath("a", "b", "c")
dirs = p.listdir()  # List[Path]
expanded = p.expanduser()
home = Path.home()
pwd = cwd()
```

### Environment Variables
```mojo
from os import getenv, setenv, unsetenv

val = getenv("VAR", default="")
ok = setenv("VAR", "value", overwrite=True)
ok = unsetenv("VAR")
```

### User Info (Linux/macOS)
```mojo
from pwd import getpwnam, getpwuid, Passwd

struct Passwd:
    pw_name: String, pw_passwd: String
    pw_uid: Int, pw_gid: Int
    pw_gecos: String, pw_dir: String, pw_shell: String

user = getpwnam("user")
user = getpwuid(uid)
```

### OS Constants
```mojo
os.sep = "/"
os.SEEK_SET = 0, os.SEEK_CUR = 1, os.SEEK_END = 2
```

## 10. I/O

```mojo
fh = FileHandle(path, mode="r"|"w"|"rw")
data = fh.read(size=-1)
data = fh.read[dtype, origin](buffer)
data = fh.read_bytes(size=-1)
pos = fh.seek(offset, whence=0)
fh.write_bytes(bytes) | write[*Ts](*args) | close()

fd = FileDescriptor(value=1)
fd.write_bytes(bytes) | read_bytes(buffer) | write[*Ts](*args)
ok = fd.isatty()

fh = open[PathLike](path, mode)
s = input(prompt="")
print[*Ts](*values, sep=" ", end="\n", flush=False, file=FileDescriptor(1))
```

## 11. Iterators

```mojo
enumerate[IterableType](ref iterable, start=0)
zip(ref iterable_a, ref iterable_b)
map[IterableType, ResultType, function](ref iterable)
count(start=0, step=1)
repeat[ElementType](element, times)
product(ref iterable_a, ref iterable_b)
```

## 12. Logging

```mojo
logger = Logger[
    level=Level.NOTSET|TRACE|DEBUG|INFO|WARNING|ERROR|CRITICAL
](fd, prefix="", source_location=False)

logger.trace|debug|info|warning|error|critical[*Ts](
    *values, sep=" ", end="\n"
)
```

## 13. Math

```mojo
val = ceil[T](value) | floor[T](value) | trunc[T](value)
val = ceildiv[T](numerator, denominator)
val = align_up|align_down(value, alignment)
val = clamp(val, lower_bound, upper_bound)
val = copysign[dtype, width](magnitude, sign)
val = acos|asin|atan[dtype, width](x)
val = atan2[dtype, width](y, x)
val = acosh|asinh|atanh[dtype, width](x)
val = cbrt[dtype, width](x)

# Constants
pi=3.14159265, tau=6.28318531, e=2.71828182, log2e=1.44269504
```

## 14. Random

```mojo
rng = Random[rounds=10](seed=0, subsequence=0, offset=0)
val = rng.step() | step_uniform()

nrng = NormalRandom[rounds=10](seed=0, subsequence=0, offset=0)
val = nrng.step_normal(mean=0, stddev=1)
```

## 15. Benchmarking

```mojo
var bench = Bench(BenchConfig(max_iters=100))
bench.bench_function[func](BenchId("name"), measures)
bench.bench_with_input[T, func](BenchId("name"), input, measures)
print(bench)
bench.dump_report()

ThroughputMeasure(BenchMetric.elements|bytes|flops, count)

bencher = Bencher(num_iters)
bencher.iter[func]() | iter_custom[func]() | iter_custom[kernel_fn](device_context)

BenchConfig(
    min_runtime_secs=0.1, max_runtime_secs=1.0,
    num_warmup_iters=10, max_batch_size=0,
    flush_denormals=True
)
```

## 16. Assertions & Debug

```mojo
constrained[cond, msg]()
debug_assert(cond, msg)
debug_assert[assert_mode="safe"](cond, msg)
debug_assert[check_fn, cpu_only=True](msg)
debug_assert[_use_compiler_assume=True](cond, msg)
```

## 17. Optimization

```mojo
@register_passable(trivial)
struct Point:
    var x: Float32
    var y: Float32

alignment2 = simd_width * sizeof(dtype)
buf.prefetch[PrefetchOptions(locality=3, cache=.data, rw=.read)](idx)
keep(value)
clobber_memory()
```

## 18. Utilities

```mojo
ptr = external_memory[dtype, address_space, alignment, name]()
with ProfileBlock[enabled=False]("name"): pass

# Semaphore
sem = Semaphore(lock, thread_id)
sem.fetch() | state() | wait(status=0) | release(status=0)

nbs = NamedBarrierSemaphore[thread_count, id_offset, max_num_barriers]
nbs.wait_eq(id, status=0) | wait_lt(id, count=0) | arrive_set(id, status=0)

# Hash
hash[T, HasherType=AHasher[0]](hashable)
hash[HasherType](bytes, n)

# Abort
abort[result: AnyType=None]() -> result
abort[result: AnyType=None, *, prefix: StringSlice="ABORT:"](message: String) -> result
```

## 19. Base64

```mojo
b64encode(input_bytes) | b64encode(input_string)
b64decode[validate=False](str)
b16encode(str), b16decode(str)
```

## 20. Variadics

```mojo
fn sum(*args: Int) -> Int:
    for i in range(len(args)):
        total += args[i]

fn sum[*T: Intable](*args: *T) -> Int:
    @parameter
    for i in range(args.__len__()):
        total += Int(args[i])
```

## 21. Compilation

```mojo
info = compile_info[func, emission_kind="asm"|"llvm"|"llvm-opt"|"object",
                    target=_current_target()]()
get_function_name[func]()
get_linkage_name[func]()
get_type_name[type]()

is_gpu[target]() | is_gpu(target)
is_cpu[target]() | is_valid_target[target]()
```

## 22. Coroutines

## Mojo Coroutines & Async

### Coroutine Struct (Built-in)
```mojo
# Coroutine[type, origins] - NOT copyable, use ^ to move
async fn compute() -> Int: return 42

async fn caller():
    var coro = compute()
    var result = await coro^  # Move with ^
```

# Casting
rebind[dest_type: AnyType](value: src_type) -> dest_type

# Fused Multiply Add
x.fma(y, z)  # Computes x * y + z

# Range check
constrained[value >= min and value <= max, "value out of range"]()

# Type check
constrained[idx in (0, 1), "idx must be 0 or 1"]()
constrained[is_same_type[T1, T2](), "types must match"]()

# Custom condition
constrained[size % 8 == 0, "size must be multiple of 8"]()

# Conditional Select
result = condition.select(true_value, false_value)

e.g.
var t = x.fma(x, y2).le(4)  # t is a boolean SIMD vector
iters = t.select(iters + 1, iters)  # Increment only where condition is true


### Runtime AsyncRT
```mojo
from runtime.asyncrt import Task, TaskGroup, create_task, parallelism_level

# Task - Scheduled async execution
var task: Task[Int, {}]
create_task(work(), task)
var result = await task^

# TaskGroup - Parallel execution
var group = TaskGroup()
group.create_task(async_fn1())
group.create_task(async_fn2())
await group  # or group.wait() for blocking

var cores = parallelism_level()
```

### Methods
```mojo
# Coroutine[type, origins]
__init__(handle: !co.routine)
__await__(var self, out result: type)
force_destroy(var self)

# RaisingCoroutine[type, lifetimes] - For raises functions
async fn work() raises -> Int: ...
```

### Entry Point
```mojo
fn main():
    async_main()()  # Call async fn + execute coroutine
```

## 23. Module System

```mojo
import module
from module import Item
from package.module import Item
import module as alias
```

## 24. Important Notes

### String & Unicode
- `len(str)` = bytes, `char_length()` = codepoints
- Valid: 0-0xD7FF, 0xE000-0x10FFFF (excludes surrogates)
- Whitespace: ASCII " \t\n\v\f\r\x1c\x1d\x1e"
- String SSO: inline ≤23 bytes (64-bit), no heap

### Collections
- KeyElement = Copyable & Movable & Hashable & EqualityComparable
- Dict/Set capacity: power of 2, min 8
- BitSet size: compile-time power of 2, ≥8
- Value semantics: assignment deep copies List/String/Dict/Set

### Compilation
- Type check needs function twice (temporary)
- Capturing needs annotation
- PTX version must match driver

### Memory & Access
- Coalesced access for optimal performance
- Async copy: 4, 8, 16 bytes
- L2 prefetch: 64, 128, 256 bytes

### Synchronization Costs
- `barrier()`: ~100 cycles
- Warp shuffle: no overhead
- Cluster sync > Block sync

## 25. Pixi Package Manager

### Installation
```sh
curl -fsSL https://pixi.sh/install.sh | bash
pixi self-update
```

### Configuration
```sh
echo 'default-channels = ["https://conda.modular.com/max-nightly", "conda-forge"]' >> $HOME/.pixi/config.toml
```

### Project Setup
```sh
pixi init project-name
cd project-name
pixi add mojo
pixi run mojo --version
```

### Package Management
```sh
pixi add "mojo~=0.25.6" "numpy<2.0"  # version specifiers
pixi add "mojo=*"                     # latest
pixi update mojo
pixi remove mojo
pixi add "python==3.11"               # control Python version
```

### Execution
```sh
pixi run mojo --version
pixi shell  # interactive shell
exit
```

### Cleanup
```sh
pixi clean  # removes environment + MEF cache
```

### Files
- `pixi.toml` - project dependencies (edit this)
- `pixi.lock` - resolved versions (auto-generated, don't edit)
