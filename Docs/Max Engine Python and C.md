# MAX Engine Reference (Python & C only)

# MAX Engine Reference (Python & C only)

## Overview

### What MAX Is
- **Language:** **Python** — build dataflow graphs with `max.graph` (`Graph`, `TensorType`, `ops.*`) and execute them via `InferenceSession`.
- **Not Mojo:** Mojo kernels (e.g., `Layout`, `TensorCore`, or low-level GPU APIs) are separate; they can back MAX ops but are authored and compiled under different rules.

### Graph Typing & Shapes
- **Tensor spec:** `TensorType(dtype, shape, device)` where `shape` may include integers, `None` (dynamic), or symbolic strings (e.g., `"batch"`).
- **Dimensions:** Static > Symbolic > Algebraic for performance. Symbolic dims must remain consistent across connected ops; incompatible equalities are rejected by the compiler.
- **Shape inference:** Ops infer output shapes from inputs. Runtime checks occur during `model.execute()`. Shape mismatches raise execution errors.

### Broadcasting & Rank Rules
- Elementwise ops follow **NumPy-style broadcasting** (right-align dimensions; size-1 expands; both >1 must match).
- Reductions accept `axis` (int or tuple). `keepdim` is not implicit — use `reshape()` or `unsqueeze()` to restore dimensions.

### Type System & Promotion
- No implicit upcasts across categories (int ↔ float) unless explicitly defined by the op. Use `cast()` for clarity.
- Math and reduction ops accumulate in **fp32** when inputs are **fp16/bf16**, unless overridden (e.g., `set_split_k_reduction_precision`).
- **Default device dtypes:** CPU = `float32`; GPU = `bfloat16`. Override per tensor/op via `dtype` or session settings.

### Layouts & Contiguity
- **Expected layouts:** Inputs → **NHWC (2D)**, **NDHWC (3D)**; Filters → **RSCF/QRSCF**.
- Ops requiring specific layouts insert internal transposes if needed (with performance cost). Prefer creating tensors directly in the expected layout.
- Some ops require contiguous inputs. Use `.contiguous()` or create tensors as contiguous to avoid implicit copies.

### Devices, Memory & Interop
- All inputs to a single op must reside on the **same device**; use `transfer_to(x, device)` to move tensors.
- **Streams:** Use `DeviceStream`; manage dependencies via `wait_for()`; synchronize as needed.
- **DLPack:** When passing ownership, the consumer must complete before the producer frees. Pinned memory improves H2D/D2H transfers.
- **Allocators:** Default = caching allocator; switch to system allocator for immediate frees under memory pressure.

### In-Place & Views
- `view()`, `reshape()`, and `rebind()` return **views** when possible; call `.contiguous()` to force a copy.
- `inplace_custom(...)` may mutate inputs. Aliasing the same buffer as both input and output is **undefined** unless explicitly documented.

### Determinism & Numerics
- `softmax()` and `logsoftmax()` are numerically stable (max-trick). Deterministic results are **not guaranteed** across devices or threads unless configured.
- `argmax()` / `argmin()` tie-breaks are implementation-defined; results may vary across runs or hardware.

### Compilation, Caching & Re-Compilation
- Graphs are **compiled lazily** on first execution for observed shapes/dtypes/devices.
- Changes in shape, dtype, or device trigger **new specialized compilations**. Monitor logs to prevent shape-thrash recompilation.

### Custom Ops
- `custom(name, device, values, out_types, parameters=None)` must define all output `TensorType`s in `out_types`.
- Side-effecting behavior should use `inplace_custom()` and document aliasing requirements.
- Custom ops **do not participate in autograd**; gradients must be implemented manually if needed.

### Errors & Diagnostics
- Errors can surface at **compile**, **warm-up**, or **execution** stages (e.g., shape/dtype mismatch, device mismatch, OOM, missing weights).
- Use `session.set_mojo_log_level("info")`, GPU profiling (`"on" | "detailed"`), and operation traces for debugging.

## 1) Core Concepts

### Data Types & Defaults
```
M_INT{1,2,4,8,16,32,64,128}, M_UINT{1,2,4,8,16,32,64,128}
M_FLOAT{16,32,64}, M_BFLOAT16
M_FLOAT8_E{3M4,4M3FN,4M3FNUZ,5M2,5M2FNUZ}
M_BOOL
size_t M_sizeOf(M_Dtype)
```

**Defaults**
- CPU tensors: **float32**
- GPU tensors: **bfloat16**
- Neural nets: training **float32**, inference **bfloat16**, quantization **int8/uint8**
- Float8: **e4m3fn** (inference), **e5m2** (gradients)

**Memory Layout**
- Diminishing stride (C-order): e.g., `int arr[1][2][3]` → shape `[1, 2, 3]` (last dim fastest)

**Dimensions**
- Static / Symbolic / Algebraic dims
- Performance guidance: **Static > Symbolic > Algebraic**

---

## 2) C API (Runtime & Execution)

```c
// Types
M_Status, M_RuntimeConfig, M_RuntimeContext
M_CompileConfig, M_AsyncCompiledModel, M_AsyncModel
M_TensorSpec, M_AsyncTensorMap

// Allocator
// kSystem: immediate free, kCaching: pooled (default)
M_setAllocatorType(M_RuntimeConfig*, M_AllocatorType);

// Execution lifecycle
M_Status *s = M_newStatus();
M_RuntimeConfig *rc = M_newRuntimeConfig();
M_setNumThreads(rc, 0);             // 0 = physical cores in first socket
M_RuntimeContext *ctx = M_newRuntimeContext(rc, s);

M_CompileConfig *cc = M_newCompileConfig();
M_setModelPath(cc, path);
M_AsyncCompiledModel *cm = M_compileModel(ctx, &cc, s);
M_waitForCompilation(cm, s);

M_AsyncModel *m = M_initModel(ctx, cm, NULL, s);
M_AsyncTensorMap *out = M_executeModelSync(ctx, m, inputs, s);

// Tensors
M_TensorSpec *spec = M_newTensorSpec(shape, rank, dtype, "name");
M_borrowTensorInto(tensor_map, data_ptr, spec, s);
M_AsyncTensor *t = M_getTensorByNameFrom(out, "name", s);
const void *data = M_getTensorData(t);

// Error handling
if (M_isError(s)) {
    M_getError(s);
    M_freeStatus(s);
}
```

**Errors surface at:** `M_waitForCompilation()`, `M_waitForModel()`, `M_executeModelSync()`.

---

## 3) Python Driver API

```python
from max import driver
from max.graph import Graph, TensorType, ops, DType
from max.graph.weights import load_weights
from max.experimental import tensor

# Devices
device = driver.CPU()
device = driver.Accelerator(id=0, device_memory_limit=bytes)
device.architecture_name
device.can_access(other_device)
device.synchronize()

# Streams
stream = driver.DeviceStream(device)
stream.wait_for(other_stream)
stream.synchronize()

# Tensors
t = tensor.Tensor(shape, dtype, device, pinned=False)
t = tensor.Tensor.from_numpy(arr)
t = tensor.Tensor.from_dlpack(arr)
t.is_contiguous
t.contiguous()
t.to(device)
t.view(dtype, shape)
t.inplace_copy_from(other)

# DLPack interop
max_tensor = tensor.Tensor.from_dlpack(torch_tensor)
external = max_tensor.__dlpack__()

# Inference session
from max.driver import InferenceSession

session = InferenceSession(
    devices=[device],
    num_threads=None
)
session.gpu_profiling("on"|"detailed"|"off")
session.set_split_k_reduction_precision("fp32"|"fp16")

model = session.load(path_or_graph)
outputs = model.execute(*inputs)

# Model state utilities (where supported)
state = model.state_dict()
model.load_state_dict(state, strict=True)
model.shard(devices)
```

---

## 4) Graph Construction (Python)

### Define a Graph
```python
from max.graph import Graph, TensorType, DType, ops

input_type = TensorType(DType.float32, (None, 256))
with Graph("name", input_types=[input_type]) as g:
    x = g.inputs[0]
    y = ops.matmul(x, w)       # w is a weight or tensor you added
    g.output(y)

# Optional subgraph (device placement)
sub = g.add_subgraph("subname", [input_type], devices=[driver.DeviceRef.GPU()])
```

### Operators (selected)

**Arithmetic & Math**
```
add, sub, mul, div, pow, mod, abs, negate
exp, log, log1p, sqrt, rsqrt, sin, cos, tanh, atanh, erf
floor, round, trunc
relu, sigmoid, silu, softmax, logsoftmax
gelu(x, approximate='none'|'tanh'|'quick')
```

**Shape**
```
reshape(x, shape), transpose(x, axis_1, axis_2), permute(x, dims)
flatten(x, start_dim=0, end_dim=-1)
squeeze(x, axis), unsqueeze(x, axis)
broadcast_to(x, shape)
concat(tensors, axis=0), stack(tensors, axis=0)
split(x, split_sizes, axis=0), chunk(x, chunks, axis=0)
```

**Indexing**
```
gather(input, indices, axis), gather_nd(input, indices, batch_dims=0)
scatter(input, updates, indices, axis), scatter_nd(input, updates, indices)
slice_tensor(x, indices)
```

**Reductions**
```
sum(x, axis=-1), mean(x, axis=-1), max(x, axis=-1), min(x, axis=-1)
argmax(x, axis=-1), argmin(x, axis=-1)
cumsum(x, axis=-1, exclusive=False, reverse=False)
```

**Linear Algebra**
```
matmul(lhs, rhs), outer(lhs, rhs)
qmatmul(encoding, config, lhs, *rhs)
```

**Convolution & Pooling**
```
conv2d(x, filter, stride=(1,1), dilation=(1,1), padding=(0,0,0,0), groups=1)
conv3d(x, filter, stride=(1,1,1), dilation=(1,1,1), padding=(0,0,0,0,0,0), groups=1)
avg_pool2d(input, kernel_size, stride=1, dilation=1, padding=0, ceil_mode=False)
max_pool2d(input, kernel_size, stride=1, dilation=1, padding=0, ceil_mode=False)
```

**Other**
```
layer_norm(input, gamma, beta, epsilon)
where(condition, x, y)
cast(x, dtype), rebind(x, shape, message='')
transfer_to(x, device)
pad(input, paddings, mode='constant', value=0)
```

**Control Flow / Custom**
```
buffer_create(type), buffer_load(buffer), buffer_store(destination, source)
buffer_store_slice(destination, source, indices)
cond(pred, out_types, then_fn, else_fn)
while_loop(initial_values, predicate, body)
call(graph, *args, prefix='')
custom(name, device, values, out_types, parameters=None)
inplace_custom(name, device, values, out_types=None, parameters=None)
```

---

## 5) Weights & Quantization (Python)

### Weights
```python
from pathlib import Path
from max.graph.weights import load_weights, Weight
from max import driver, DType, QuantizationEncoding

weights = load_weights([Path("model.safetensors")])

# Inspect & allocate
weights.model.layers[0].attention.wq.exists()
weights.model.layers[0].attention.wq.allocate(dtype=DType.float16, shape=(1024,1024), device=driver.DeviceRef.GPU(0))
data = weights.model.layers[0].attention.wq.data()

# Iterate
for name, weight in weights.model.layers[0].items():
    arr = weight.data()

# Create & add
w = Weight(
    name="w",
    dtype=DType.float32,
    shape=(768, 768),
    device=driver.DeviceRef.GPU(0),
    quantization_encoding=QuantizationEncoding.Q4_K
)
w_tensor = g.add_weight(w, force_initial_weight_on_host=True)

# Shard across devices
weight.shard([driver.DeviceRef.GPU(0), driver.DeviceRef.GPU(1)])
```

### Quantization config
```python
from max.graph import QuantizationConfig

qcfg = QuantizationConfig(
    quant_method="gptq",
    bits=4,
    group_size=128,
    desc_act=False,
    sym=False
)
```

---

## 6) Attention & Transformers (Python)

```python
# Multi-head attention
ops.MultiheadAttention(
    num_attention_heads, hidden_size,
    devices=None, dtype=DType.float32,
    scale=None, stacked_qkv=False,
    qkv_has_bias=False, o_proj_has_bias=False
)

# Ragged attention & fused kernels
ops.RaggedAttention(
    mask_variant, num_attention_heads, num_key_value_heads,
    hidden_size, kv_params, devices=None, dtype=DType.float32,
    scale=None, clip_qkv=None
)

ops.flash_attention_ragged(
    kv_params, input, input_row_offsets, kv_collection,
    layer_idx, mask_variant, scale,
    local_window_size=-1, sink_weights=None
)

ops.cross_attention_ragged(
    kv_params, input, input_row_offsets, kv_collection,
    layer_idx, mask_variant, kv_input_row_offsets,
    q_max_seq_len, scale, local_window_size=-1
)

ops.fused_qkv_ragged_matmul(
    kv_params, input, input_row_offsets, wqkv,
    kv_collection, layer_idx, n_heads, bias=None
)

ops.fused_qk_ragged_rope(
    kv_params, input, input_row_offsets, kv_collection,
    freqs_cis, layer_idx, interleaved=True,
    position_ids=None, mrope_section=None
)
```

### Sampling parameters
```python
from max.graph import SamplingParams

params = SamplingParams(
    top_k=-1, top_p=1.0, min_p=0.0, temperature=1.0,
    frequency_penalty=0.0, presence_penalty=0.0,
    repetition_penalty=1.0,
    max_new_tokens=None, min_new_tokens=0,
    ignore_eos=False, stop=[], stop_token_ids=[],
    detokenize=True, seed=None, logits_processors=[]
)
```

---

## 7) Diagnostics (Python)

```python
from max.diagnostics.gpu import GPUDiagContext, BackgroundRecorder

with GPUDiagContext() as ctx:
    stats = ctx.get_stats()

with BackgroundRecorder() as r:
    run_workload()
```

---

## 8) Important Constraints & Notes (MAX graph level)

- **Devices & streams**
  - All inputs to a given op must be on the **same device**. Use `transfer_to(x, device)` to move tensors.
  - Use `DeviceStream` and `wait_for` to coordinate work across streams; call `synchronize()` before reading host results.

- **Shapes & broadcasting**
  - Elementwise ops follow **NumPy-style broadcasting** (right-align dims; size-1 expands).
  - Reductions accept `axis` (int or tuple). Use `unsqueeze/reshape` as needed to restore dimensions.

- **Dtypes & precision**
  - Prefer explicit `cast` when mixing ints/floats.
  - Many reductions and large GEMMs may **accumulate in fp32** when inputs are fp16/bf16, or follow the precision set via session policies (e.g., `set_split_k_reduction_precision`).

- **Layouts & contiguity**
  - Expected input layouts: **NHWC (2D)**, **NDHWC (3D)**; filter layouts: **RSCF (2D)**, **QRSCF (3D)**.
  - Some ops may insert internal transposes if layout doesn’t match (perf overhead). Prefer creating tensors in the expected layout.
  - Certain ops require **contiguous** inputs; call `.contiguous()` to avoid implicit copies.

- **Weights & memory**
  - Default allocator is **caching** in the C runtime; consider system allocator for memory-sensitive flows.
  - When using DLPack, ensure producer tensors remain alive until the consumer finishes.

- **Error surfaces & debug**
  - Errors typically surface during **compilation**, **model init**, or **execution** (shape/dtype mismatch, device mismatch, OOM, or missing weights).
  - Use `gpu_profiling("detailed")` and driver/device introspection to trace bottlenecks.

---

## 9) Queues & Utilities (Python)

```python
# Simple producer/consumer helpers (where provided)
MAXPushQueue.put_nowait(item)
MAXPullQueue.get_nowait()
drain_queue(pull_queue, max_items=None)
get_blocking(pull_queue)
```

```python
# Serialization (MsgPack + NumPy)
from max.serialization import (
    msgpack_numpy_encoder, msgpack_numpy_decoder
)
import msgpack

encoder = msgpack_numpy_encoder(use_shared_memory=False, shared_memory_threshold=0)
decoder = msgpack_numpy_decoder(type_, copy=True)

data = msgpack.packb(obj, default=encoder)
obj2 = msgpack.unpackb(data, object_hook=decoder)
```

---

## 10. Python Interop

### PythonObject
```python
from python import Python

PythonObject()  # None
PythonObject(value: Bool/Int/Float/String/StringLiteral/StringSlice)
PythonObject(slice: Slice)
PythonObject([1, 2, 3])  # List
PythonObject({1, 2, 3})  # Set
PythonObject({"key": value})  # Dict
PythonObject(*, from_owned: PyObjectPtr)
PythonObject(*, from_borrowed: PyObjectPtr)
PythonObject[T: Movable](*, alloc: T)

obj[key], obj[key] = value
obj.attr, obj.attr = value
obj(*args, **kwargs)
for item in obj: pass
len(obj), hash(obj), bool(obj)
obj is other
key in obj

# Operators: +, -, *, /, //, %, **, <<, >>, &, |, ^, ~, unary -, unary +
# Comparison: <, <=, ==, !=, >, >= (return PythonObject)
# In-place: +=, -=, *=, /=, //=, %=, **=, <<=, >>=, &=, |=, ^=

Python.int(obj), Python.float(obj), Python.str(obj), Python.type(obj)
Python.is_true(obj) -> Bool

obj.steal_data() -> PyObjectPtr
obj.unsafe_get_as_pointer[dtype: DType]() -> UnsafePointer[Scalar[dtype]]
obj.downcast_value_ptr[T: AnyType](*, func: Optional[StringSlice]=None) -> UnsafePointer[T]
obj.unchecked_downcast_value_ptr[mut: Bool, origin: Origin[mut], T: AnyType](
    ref [origin] self
) -> UnsafePointer[T, mut, origin]
```

### Python Module
```python
Python.import_module(module: String) -> PythonObject
Python.add_to_path(dir_path: StringSlice)
Python.evaluate(expr: String, file: Bool=False, name: StringSlice="__main__") -> PythonObject

Python.create_module(name: StringSlice) -> PythonObject
Python.add_functions(module: PythonObject, functions: List[PyMethodDef])
Python.add_object(module: PythonObject, name: String, value: PythonObject)

Python.dict[V: ConvertibleToPython & Copyable & Movable=PythonObject](
    *, **kwargs: V
) -> PythonObject
Python.dict[
    K: ConvertibleToPython & Copyable & Movable=PythonObject,
    V: ConvertibleToPython & Copyable & Movable=PythonObject
](tuples: Span[Tuple[K, V]]) -> PythonObject

Python.list[T: ConvertibleToPython & Copyable & Movable](values: Span[T]) -> PythonObject
Python.list[*Ts: ConvertibleToPython & Copyable](*values: *Ts) -> PythonObject
Python.tuple[*Ts: ConvertibleToPython & Copyable](*values: *Ts) -> PythonObject
Python.none() -> PythonObject
```

### Module Builder
```python
from python.bindings import PythonModuleBuilder, PythonTypeBuilder

var builder = PythonModuleBuilder(name: StringSlice)
var builder = PythonModuleBuilder(module: PythonObject)

builder.add_type[T: Representable](type_name: StringSlice) -> ref PythonTypeBuilder

builder.def_function[func_type: AnyTrivialRegType, func: PyObjectFunction[...]](
    func_name: StringSlice, docstring: StringSlice=""
)

builder.def_py_function[func: fn(mut PythonObject, mut PythonObject) -> PythonObject](
    func_name: StringSlice, docstring: StringSlice=""
)
# ... other overloads with raises, 3 args, etc.

builder.def_py_c_function(
    func: fn(PyObjectPtr, PyObjectPtr) -> PyObjectPtr,
    func_name: StringSlice, docstring: StringSlice=""
)

module = builder.finalize() -> PythonObject
```

### Type Builder
```python
var type_builder = PythonTypeBuilder(type_name: StringSlice, *, basicsize: Int)
var type_builder = PythonTypeBuilder.bind[T: Representable](type_name: StringSlice)

type_builder.finalize(module: PythonObject)

type_builder.def_init_defaultable[T: Defaultable & Movable]()
type_builder.def_py_init[T: Movable, init_func: fn(PythonObject, PythonObject) -> T]()
type_builder.def_py_init[T: Movable, init_func: fn(PythonObject, PythonObject) raises -> T]()

type_builder.def_method[method_type, method: PyObjectFunction[...]](
    method_name: StringSlice, docstring: StringSlice=""
)

type_builder.def_staticmethod[method_type, method: PyObjectFunction[...]](
    method_name: StringSlice, docstring: StringSlice=""
)

type_builder.def_py_method[method: fn(mut PythonObject, mut PythonObject) -> PythonObject,
                           static_method: Bool=False](
    method_name: StringSlice, docstring: StringSlice=""
)
# ... other overloads

type_builder.def_py_c_method[static_method: Bool=False](
    method: fn(PyObjectPtr, PyObjectPtr) -> PyObjectPtr,
    method_name: StringSlice, docstring: StringSlice=""
)

struct PyMojoObject[T: AnyType]:
    var ob_base: PyObject
    var mojo_value: T
    var is_initialized: Bool

py_type = lookup_py_type_object[T: AnyType]() -> PythonObject

check_arguments_arity(arity: Int, args: PythonObject)
check_arguments_arity(arity: Int, args: PythonObject, func_name: StringSlice)
ptr = check_and_get_arg[T: AnyType](func_name: StringSlice, py_args: PythonObject, index: Int) -> UnsafePointer[T]
ptr = check_and_get_or_convert_arg[T: ConvertibleFromPython](
    func_name: StringSlice, py_args: PythonObject, index: Int
) -> UnsafePointer[T]

trait ConvertibleToPython:
    fn to_python_object(var self) -> PythonObject

trait ConvertibleFromPython:
    fn __init__(out self, obj: PythonObject)
```

### Python Module Export
```python
@export
fn PyInit_module_name() -> PythonObject:
    var m = PythonModuleBuilder("module_name")
    m.def_function[func]("func")
    _ = m.add_type[Type]("Type").def_py_init[Type.py_init]()
    return m.finalize()

@staticmethod
fn py_init(out self, args: PythonObject, kwargs: PythonObject) raises

@staticmethod
fn method(py_self: PythonObject) -> PythonObject
```
