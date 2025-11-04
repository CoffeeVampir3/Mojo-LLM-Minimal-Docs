# MAX Engine
# Data Types
M_INT{1,2,4,8,16,32,64,128}, M_UINT{1,2,4,8,16,32,64,128}, M_FLOAT{16,32,64}, M_BFLOAT16, M_FLOAT8_E{3M4,4M3FN,4M3FNUZ,5M2,5M2FNUZ}, M_BOOL
size_t M_sizeOf(M_Dtype)
Defaults: CPU f32, GPU bf16. NN: train f32, infer bf16, quant i8/u8. FP8: e4m3fn (infer), e5m2 (grad)
Layout: C-order (last dim fastest). Dims: Static > Symbolic > Algebraic

# C API
M_Status *s = M_newStatus(); M_RuntimeConfig *rc = M_newRuntimeConfig(); M_setNumThreads(rc, 0); M_RuntimeContext *ctx = M_newRuntimeContext(rc, s)
M_setAllocatorType(M_RuntimeConfig*, kSystem|kCaching)
M_CompileConfig *cc = M_newCompileConfig(); M_setModelPath(cc, path); M_AsyncCompiledModel *cm = M_compileModel(ctx, &cc, s); M_waitForCompilation(cm, s)
M_AsyncModel *m = M_initModel(ctx, cm, NULL, s); M_AsyncTensorMap *out = M_executeModelSync(ctx, m, inputs, s)
M_TensorSpec *spec = M_newTensorSpec(shape, rank, dtype, "name"); M_borrowTensorInto(tensor_map, data_ptr, spec, s)
M_AsyncTensor *out = M_getTensorByNameFrom(outputs, "name", s); const void *data = M_getTensorData(out)
M_setMojoDefineBool/Int/String(ctx, "key", val)
if (M_isError(s)) { M_getError(s); M_freeStatus(s); }

# Python API
from max import driver; from max.graph import Graph, TensorType, ops; from max.graph.weights import load_weights; from max.experimental import tensor
device = driver.CPU()|driver.Accelerator(id=0, device_memory_limit=bytes)
device.architecture_name, device.can_access(other), device.synchronize()
stream = driver.DeviceStream(device); stream.wait_for(other)|synchronize()
t = Tensor(shape, dtype, device, pinned=False)|from_numpy(arr)|from_dlpack(arr)
t.is_contiguous, contiguous(), to(device), view(dtype, shape), inplace_copy_from(other), __dlpack__()
session = InferenceSession(devices=[device], num_threads=None, custom_extensions=["ops.mojopkg", "dir/"])
session.set_mojo_log_level("info"), gpu_profiling("on"|"detailed"|"off"), set_split_k_reduction_precision("fp32"|"fp16")
model = session.load(path_or_graph); outputs = model.execute(*inputs)

with Graph("name", input_types=[TensorType(DType.f32, (None, 256))]) as g: x = g.inputs[0]; y = ops.matmul(x, w); g.output(y)
sub = graph.add_subgraph(name, input_types, devices=[DeviceRef.GPU()])

# Ops: Arithmetic
add, sub, mul, div, pow, mod, abs, negate, exp, log, log1p, sqrt, rsqrt, sin, cos, tanh, atanh, erf, floor, round, trunc
relu, sigmoid, silu, softmax, logsoftmax, gelu(x, approximate='none'|'tanh'|'quick')

# Shape
reshape(x, shape), transpose(x, axis_1, axis_2), permute(x, dims), flatten(x, start_dim=0, end_dim=-1), squeeze(x, axis), unsqueeze(x, axis)
broadcast_to(x, shape), concat(tensors, axis=0), stack(tensors, axis=0), split(x, split_sizes, axis=0), chunk(x, chunks, axis=0)

# Indexing
gather(input, indices, axis), gather_nd(input, indices, batch_dims=0), scatter(input, updates, indices, axis), scatter_nd(input, updates, indices), slice_tensor(x, indices)

# Reductions
sum/mean/max/min/argmax/argmin(x, axis=-1), cumsum(x, axis=-1, exclusive=False, reverse=False)

# Linear Algebra
matmul(lhs, rhs), outer(lhs, rhs), qmatmul(encoding, config, lhs, *rhs)

# Conv & Pool
conv2d(x, filter, stride=(1,1), dilation=(1,1), padding=(0,0,0,0), groups=1)
conv3d(x, filter, stride=(1,1,1), dilation=(1,1,1), padding=(0,0,0,0,0,0), groups=1)
avg_pool2d/max_pool2d(input, kernel_size, stride=1, dilation=1, padding=0, ceil_mode=False)

# Other
layer_norm(input, gamma, beta, epsilon), where(condition, x, y), cast(x, dtype), rebind(x, shape, message='')
transfer_to(x, device), pad(input, paddings, mode='constant', value=0)
buffer_create(type), buffer_load(buffer), buffer_store(destination, source), buffer_store_slice(destination, source, indices)
cond(pred, out_types, then_fn, else_fn), while_loop(initial_values, predicate, body), call(graph, *args, prefix='')
custom(name, device, values, out_types, parameters=None), inplace_custom(name, device, values, out_types=None, parameters=None)

# Attention
MultiheadAttention(num_attention_heads, hidden_size, devices=None, dtype=f32, scale=None, stacked_qkv=False, qkv_has_bias=False, o_proj_has_bias=False)
RaggedAttention(mask_variant, num_attention_heads, num_key_value_heads, hidden_size, kv_params, devices=None, dtype=f32, scale=None, clip_qkv=None)
flash_attention_ragged(kv_params, input, input_row_offsets, kv_collection, layer_idx, mask_variant, scale, local_window_size=-1, sink_weights=None)
cross_attention_ragged(kv_params, input, input_row_offsets, kv_collection, layer_idx, mask_variant, kv_input_row_offsets, q_max_seq_len, scale, local_window_size=-1)
fused_qkv_ragged_matmul(kv_params, input, input_row_offsets, wqkv, kv_collection, layer_idx, n_heads, bias=None)
fused_qk_ragged_rope(kv_params, input, input_row_offsets, kv_collection, freqs_cis, layer_idx, interleaved=True, position_ids=None, mrope_section=None)

# Quantization
QuantizationConfig(quant_method="gptq", bits=4, group_size=128, desc_act=False, sym=False)

# Weights
weights = load_weights([Path("model.safetensors")]); weights.model.layers[0].attention.wq.exists()|allocate(dtype, shape, device)|data()
for name, weight in weights.model.layers[0].items(): data = weight.data()
Weight(name="w", dtype=DType.f32, shape=(768, 768), device=DeviceRef.GPU(0), quantization_encoding=QuantizationEncoding.Q4_K)
weight.shard([DeviceRef.GPU(0), DeviceRef.GPU(1)])
w = Weight(name, shape, dtype); w_tensor = graph.add_weight(w, force_initial_weight_on_host=True)

# State
model.state_dict(), load_state_dict(state_dict, strict=True), shard(devices)

# Sampling
SamplingParams(top_k=-1, top_p=1.0, min_p=0.0, temperature=1.0, frequency_penalty=0.0, presence_penalty=0.0, repetition_penalty=1.0, max_new_tokens=None, min_new_tokens=0, ignore_eos=False, stop=[], stop_token_ids=[], detokenize=True, seed=<random>, logits_processors=[])

# Queues
MAXPushQueue.put_nowait(item); MAXPullQueue.get_nowait(); drain_queue(pull_queue, max_items=None); get_blocking(pull_queue)

# Serialization
encoder = msgpack_numpy_encoder(use_shared_memory=False, shared_memory_threshold=0); decoder = msgpack_numpy_decoder(type_, copy=True)
msgpack.packb(obj, default=encoder); msgpack.unpackb(data, object_hook=decoder)

# Storage
await window.storage.set/get/delete('key', value, shared=False); await window.storage.list('prefix:')

# Eager
x = tensor.Tensor.ones((2, 3), dtype, device); result = x + y; result.item()

# Diagnostics
with GPUDiagContext() as ctx: stats = ctx.get_stats()
with BackgroundRecorder() as r: run_workload()

# Layout Tensor
from layout import LayoutTensor, Layout
from layout.layout_tensor import LayoutTensorIter, ThreadScope, copy_dram_to_{local,sram,sram_async}, copy_local_to_{dram,local,shared}, copy_sram_to_{dram,local}, cp_async_{k_major,mn_major}
from layout.math import sum, max, mean, variance, outer_product_acc
from layout.runtime_layout import RuntimeLayout, make_layout, coalesce
from layout.runtime_tuple import RuntimeTuple
from layout.swizzle import Swizzle, ComposedLayout, make_swizzle, make_ldmatrix_swizzle
from layout.tensor_core import TensorCore, TiledTensorCore, get_mma_shape, get_fragment_size
from layout.tensor_core_async import TensorCoreAsync, wgmma_c_layout
from layout.tma_async import PipelineState, SharedMemBarrier, TMATensorTile

iter = LayoutTensorIter[mut, dtype, layout, origin](ptr, bound, stride|runtime_layout, offset=0)
tensor = iter[self]|get(); next_iter = iter.next(steps)|next_unsafe(steps); iter += steps; reshaped = iter.reshape[dst_layout](); casted = iter.bitcast[new_type]()
ThreadScope.BLOCK|WARP

# Memory Copy
copy_dram_to_local[src_thread_layout, num_threads, thread_scope, block_dim_count, cache_policy](dst, src, src_base, offset|bounds)
copy_dram_to_sram[src_thread_layout, dst_thread_layout, swizzle, num_threads, thread_scope, block_dim_count](dst, src)
copy_dram_to_sram_async[src_thread_layout, dst_thread_layout, swizzle, fill, eviction_policy, num_threads, block_dim_count](dst, src)
copy_local_to_dram[dst_thread_layout, num_threads, thread_scope, block_dim_count](dst, src|dst_base)
copy_local_to_local(dst, src); copy_local_to_shared[thread_layout, swizzle, num_threads, thread_scope, block_dim_count, row_major](dst, src)
copy_sram_to_dram[thread_layout, swizzle, num_threads, block_dim_count, binary_op](dst, src)
copy_sram_to_local[src_warp_layout, axis](dst, src)
cp_async_k_major[dtype, eviction_policy](dst, src); cp_async_mn_major[dtype, eviction_policy](dst, src)

# Math
sum/max[axis](inp, outp)|result = sum/max[axis](inp); result = max[dtype, layout](x, y)
scalar = mean(src); mean[reduce_axis](src, dst); scalar = variance(src, correction=1)
outer_product_acc(res, lhs, rhs)

# RuntimeLayout
layout = RuntimeLayout[layout, element_type, linear_idx_type]()|RuntimeLayout[layout, ...](shape, stride)|row_major/col_major[rank](shape)
idx = layout(i)|layout[t](idx_tuple); coords = layout.idx2crd[t](idx); size = layout.size(); dim = layout.dim(i)
casted = layout.cast[dtype](); sub = layout.sublayout[i]()
coalesced = coalesce[l, keep_rank](layout); combined = make_layout[l1, l2](a, b)

# RuntimeTuple
t = RuntimeTuple[S, element_type]()|RuntimeTuple[S, element_type](*values|index_list)
elem = t[i]; t[i] = val; scalar = t.get_int(); i = int(t)
concatenated = t.concat[R](rhs); flat = t.flatten(); casted = t.cast[dtype]()
prod = product[t](tuple); prefix = prefix_product[t](tuple)
idx = crd2idx[crd_t, shape_t, stride_t, out_type](crd, shape, stride); coords = idx2crd[idx_t, shape_t, stride_t](idx, shape, stride|shape)
result = shape_div[a_t, b_t](a, b)

# Swizzle
swizzle = Swizzle(bits, base, shift); result = swizzle(index|offset)
swizzle = make_swizzle[num_rows, row_size, access_size]()|make_swizzle[dtype, mode]()|make_ldmatrix_swizzle[dtype, row_size, log2_vector_width]()
composed = ComposedLayout[LayoutA, LayoutB, offset](layout_a, layout_b); result = composed(idx, offset_val)

# TensorCore
tc = TensorCore[out_type, in_type, shape, transpose_b]()
a_frag = tc.load_a[swizzle](a|warp_tile, fragments, mma_tile_coord_k)
b_frag = tc.load_b[swizzle](b|warp_tile, fragments, mma_tile_coord_k|scales, warp_tile_coord_n|mma_tile_coord_k)
c_frag = tc.load_c(c); d = tc.mma_op(a, b, c)|tc.mma(a_frag, b_frag, c_frag); tc.store_d(d_dst, d_src)
shapes = TensorCore.get_shapes[out_type, in_type](); shape = get_mma_shape[input_type, accum_type, shape_id](); frag_size = get_fragment_size[mma_shape]()
TiledTensorCore[out_type, in_type, shape, group_size, transpose_b].mma[swap_a_b](a, b, c)

# TensorCoreAsync
tca = TensorCoreAsync[c_type, a_type, b_type, mma_shape, a_swizzle, b_swizzle, transpose_b]()
tca.wgmma[num_warp_groups, scale_c, scale_a, scale_b, num_k_iters](a_smem, b_smem, c_reg, wg_idx)|wgmma(a_frag, b_smem, c_reg)
tca.arrive(); tca.commit_group(); tca.wait_group[group]()
layout = tile_layout_k_major[dtype, BM, BK, swizzle_mode]()|tile_layout_mn_major[dtype, mn_dim, k_dim, swizzle_mode]()|tile_to_descriptor[dtype, layout, is_k_major]()
layouts = wgmma_c_layout[mma_m, mma_n, C](); warpgroup_fence[accum_type, accum_layout](accum)

# Pipeline
state = PipelineState[num_stages]()|PipelineState[num_stages](index, phase, count)
idx = state.index(); phase = state.phase(); state.step(); next_state = state.next()
barrier = SharedMemBarrier(); barrier.init(num_threads); barrier.expect_bytes(bytes); barrier.arrive_and_expect_bytes(bytes, cta_id, pred)
barrier.wait(phase)|wait_acquire[scope](phase); barrier.arrive()|arrive_cluster(cta_id, count)

# TMA
tile = TMATensorTile[dtype, layout, desc_layout, is_k_major](descriptor); tile.prefetch_descriptor()
tile.async_copy[cta_group](dst, mem_barrier, (x, y))|async_copy_3d(dst, mem_barrier, (x, y, z))
tile.async_multicast_load[cta_group](dst, mem_barrier, coords, multicast_mask)|async_multicast_load_partitioned[tma_rows, tma_load_size](dst, mem_barrier, rank, coords, multicast_mask)
tile.async_store(src, (x, y))

# Mojo Layout
layout = Layout.row_major(rows, cols)|col_major(rows, cols)|Layout(shape_tuple, stride_tuple)
layout = tile_to_shape(tile_layout, final_shape)|blocked_product(tile, tiler)|make_ordered_layout(shape, order)
idx = layout(coords); coords = layout.idx2crd(idx); size = layout.size(); cosize = layout.cosize(); rank = layout.rank()
tuple = IntTuple(1, 2, 3)|IntTuple(IntTuple(2, 2), IntTuple(3, 3))

# LayoutTensor
storage = InlineArray[Float32, size](uninitialized=True); tensor = LayoutTensor[DType.f32, layout](storage)
dev_buf = ctx.enqueue_create_buffer[dtype](size); tensor = LayoutTensor[dtype, layout](dev_buf)
tile = LayoutTensor[dtype, layout, MutableAnyOrigin, address_space=AddressSpace.SHARED].stack_allocation()
element = tensor[x, y][0]; elements = tensor.load[width](x, y); tensor.store(x, y, values)
tile = tensor.tile[tile_h, tile_w](tile_row, tile_col); iter = tensor.tiled_iterator[tile_h, tile_w, axis=1](row, col); tile = iter[]; iter += 1
v_tensor = tensor.vectorize[1, simd_width](); fragment = tensor.distribute[thread_layout](thread_id)
dst.copy_from(src); shared.copy_from_async(global); async_copy_wait_all()

# Lifecycle
fn __init__(out self, args); fn __del__(deinit self); fn __copyinit__(out self, existing: Self); fn __moveinit__(out self, deinit existing: Self)
@fieldwise_init; struct MyType(Copyable, Movable, ImplicitlyCopyable); @register_passable("trivial") struct TrivialType

# Operators
fn __pos/neg/invert__(self) -> Self; fn __add/radd/iadd__(self|mut self, rhs: Self) -> Self|void
fn __eq/ne/lt/le/gt/ge__(self, other: Self) -> Bool; result = simd1.eq/ne/lt/le/gt/ge(simd2)
fn __getitem__(self, idx: Int) -> T; fn __setitem__(mut self, idx: Int, val: T)

# Parameters
fn foo[count: Int](msg: String); fn foo[dtype: DType, //, value: Scalar[dtype]](); fn foo[*values: Int](); fn foo[a: Int = 3, msg: String = "default"]()
fn func(vec: SIMD)|func(v: SIMD[DType.f32, _])
alias Float16 = SIMD[DType.f16, 1]; alias TwoFloats[dtype: DType] = SIMD[dtype, 2]
@parameter for i in range(count)

# Pointers
ptr = UnsafePointer[Int].alloc(count); ptr.init_pointee_copy(value)|init_pointee_move(value^); value = ptr[]; ptr[] = new_value; ptr[3] = value; ptr.destroy_pointee(); ptr.free()
offset_ptr = ptr + 2; ptr += 1
values = ptr.load[width]()|strided_load[width](stride); ptr.store(values)|strided_store[width](values, stride); values = ptr.gather(offsets); ptr.scatter(values, offsets)
new_ptr = ptr.bitcast[NewType]()
ptr = OwnedPointer(value); value = ptr[]; shared = ArcPointer(value); copy = shared
ptr = Pointer(to=value)

# Python
from python import Python; np = Python.import_module("numpy"); builtins = Python.import_module("builtins"); Python.add_to_path("."); my_module = Python.import_module("my_module")
py_obj = PythonObject(mojo_value); mojo_int = Int(py_obj); mojo_str = String(py_obj); ptr = py_obj.downcast_value_ptr[MyStruct]()
@export fn PyInit_module_name() -> PythonObject: var m = PythonModuleBuilder("module_name"); m.def_function[func]("func"); _ = m.add_type[Type]("Type").def_py_init[Type.py_init](); return m.finalize()
@staticmethod fn py_init(out self, args: PythonObject, kwargs: PythonObject) raises; @staticmethod fn method(py_self: PythonObject) -> PythonObject

# Structs
@fieldwise_init struct MyStruct(Copyable, Movable): var field1: Int; var field2: String; fn method(self) -> Result; fn mutating(mut self); @staticmethod fn static_method(args)
fn __init__(out self, args); fn __del__(deinit self); fn __getitem/setitem/len/str/repr__(self); fn write_to(self, mut writer: Writer)

# Traits
trait MyTrait: fn required_method(self); fn default_method(self); alias AssociatedType: Constraint
struct MyStruct(MyTrait): alias AssociatedType = ConcreteType; fn required_method(self)
fn generic[T: MyTrait](value: T)|generic(value: Some[MyTrait])
alias Combined = Trait1 & Trait2; fn func[T: Trait1 & Trait2](val: T)
fn method[U: Writable & Movable, //](self: Container[U])

# Numeric
Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Int, UInt; Float16, Float32, Float64
vec = SIMD[DType.f32, 4](1.0, 2.0, 3.0, 4.0); result = vec1 + vec2|vec * scalar
result = Float32(int_value)|simd1.cast[DType.i32]()
0xFF, 0o77, 0b1010; 3.14, 1.2e9

# Strings
s = "Hello" + " World"; s *= 3; if "sub" in s; char = s[0]; substring = s[start:end:step]
alias CONST = "compile time"; alias MULTI = """multiline"""

# Collections
list = List[Int]()|List[Int](capacity=1024)|List[Int](length=10, fill=0)|[1, 2, 3]
list.append(4)|insert(idx, val)|pop()|pop(idx)|reserve(capacity)|resize(new_size, value)|resize(unsafe_uninit_length=n)
list.unsafe_get(idx)|unsafe_set(idx, val)|unsafe_ptr(); for ref item in list: item += 1

dict = Dict[String, Int]()|Dict[String, Int](power_of_two_initial_capacity=1024)|{"key": value}
dict[key] = value; dict.get(key)|get(key, default); dict.pop(key)|pop(key, default); dict.keys()|values()|items()|update(other); dict | other

set = Set[Int](1, 2, 3)|{1, 2, 3}; set.add(val)|remove(val)|discard(val)|pop(); val in set
set1 | set2; set1 & set2; set1 - set2; set1 ^ set2; set1 < set2; set1 <= set2

deque = Deque[Int](capacity=64)|Deque[Int](maxlen=100); deque.append(val)|appendleft(val)|pop()|popleft()|insert(idx, val); deque[idx]; deque.rotate(n)

counter = Counter[String]("a", "a", "b"); counter[key]; counter.most_common(n)|total()
counter1 + counter2; counter1 - counter2; counter1 & counter2; counter1 | counter2

list = LinkedList[Int](1, 2, 3); list.append(val)|prepend(val)|pop()|pop(idx); list[idx]; list.reverse()|insert(idx, val)

String()|String(capacity=1024)|String(unsafe_uninit_length=n)|String(bytes=span)|String(unsafe_from_utf8_ptr=ptr)
str.capacity()|byte_length(); len(str.codepoints()); str.unsafe_ptr()|unsafe_ptr_mut(capacity)|unsafe_cstr_ptr()|as_bytes()
str.reserve(capacity)|resize(length, fill_byte)|resize(unsafe_uninit_length=n)
str += other; str.join(list)|split(sep)|strip()|lower()|upper()|replace(old, new)|find(substr, start)|count(substr)|startswith(prefix, start, end)|format(*args)
atol(str, base=10); atof(str); chr(codepoint); ord(str)

slice = str.as_string_slice(); slice.codepoints()|codepoint_slices(); slice[idx]|slice[start:end]

cp = Codepoint.from_u32(val)|ord("a")|Codepoint(unsafe_unchecked_codepoint=val)
cp.to_u32()|utf8_byte_length()|unsafe_write_utf8[optimize_ascii=True](ptr)
Codepoint.unsafe_decode_utf8_codepoint(span)
cp.is_ascii()|is_ascii_digit()|is_ascii_upper()|is_ascii_lower()|is_python_space()|is_posix_space()

opt = Optional(value)|Optional[Int](None); opt.value()|unsafe_value()|take()|unsafe_take()|or_else(default); if opt

interval = Interval(start, end); interval.overlaps(other)|union(other)|intersection(other); val in interval

tree = IntervalTree[Int, String](); tree.insert((start, end), data); tree.search((start, end))

# Module
import module; from module import Item; from package.module import Item; import module as alias

# Traits
Copyable, ImplicitlyCopyable, Movable, Defaultable, Sized, Intable, IntableRaising, Stringable, StringableRaising, Representable, Writable, Writer
Boolable, Hashable, KeyElement, Comparable, EqualityComparable, Absable, Powable, Roundable, AnyType, PathLike, Indexer

# Memory & Ownership
fn read_only(val: Int)|fn mutable(mut val: Int)|fn take_ownership(var val: Int); transfer(val^)
fn with_origin[origin: Origin](ref [origin] data: Type) -> ref [origin] Type; origin_of(value)|origin_of(a, b)
ref item_ref = list[0]; item_ref += 1

# SIMD & Vectorization
vectorize[func, simd_width, unroll_factor=2, size=1024]()|vectorize[func, simd_width](size)
@parameter fn closure[width: Int](i: Int): ptr.store[width=width](i, value)
bit_reverse(val); count_leading_zeros(val); count_trailing_zeros(val); pop_count(val); rotate_bits_left[shift](x)
next_power_of_two(val); prev_power_of_two(val); log2_ceil(val); log2_floor(val)

# Parallelization
parallelize[func](num_work_items, num_workers); elementwise[func, simd_width, target="gpu"](shape, device_context)
tile[workgroup_fn, tile_sizes](offset, upperbound)|tile[workgroup_fn, sizes_x, sizes_y](off_x, off_y, bound_x, bound_y)

# Buffers
buf = NDBuffer[DType.f32, 2, origin](ptr, shape)
buf.load[width=4, alignment=16](idx)|store[width=4, alignment=16](idx, val); buf.tile[tile_sizes](tile_coords); buf.is_contiguous()|flatten()
buf = NDBuffer.stack_allocation[alignment=16]()
partial_simd_load[dtype, width](ptr, lbound, rbound, pad_value); partial_simd_store[dtype, width](ptr, lbound, rbound, data)

# Reductions
reduce[map_fn, reduce_fn, reduce_axis](src, dst, init); reduce_boolean[reduce_fn, continue_fn](src, init)
sum[dtype, input_fn, output_fn](input_shape, reduce_dim, context); mean[dtype, input_fn, output_fn](input_shape, reduce_dim, output_shape, context)

# Benchmarking
var bench = Bench(BenchConfig(max_iters=100)); bench.bench_function[func](BenchId("name"), measures)|bench_with_input[T, func](BenchId("name"), input, measures); print(bench); bench.dump_report()
ThroughputMeasure(BenchMetric.elements|bytes|flops, count)
bencher = Bencher(num_iters); bencher.iter[func]()|iter_custom[func]()|iter_custom[kernel_fn](device_context)
BenchConfig(min_runtime_secs=0.1, max_runtime_secs=1.0, num_warmup_iters=10, max_batch_size=0, flush_denormals=True)

# Assertions
constrained[cond, msg](); debug_assert(cond, msg)|debug_assert[assert_mode="safe"](cond, msg)|debug_assert[check_fn, cpu_only=True](msg)|debug_assert[_use_compiler_assume=True](cond, msg)

# Bool
all(list)|any(list); all(simd_vector)|any(simd_vector)

# Slicing
slice(end)|slice(start, end)|slice(start, end, step); Slice(Optional[Int], Optional[Int], Optional[Int]); slice_obj.indices(length)

# Coroutines
result = await coroutine; coroutine.force_destroy()

# Optimization
@register_passable(trivial) struct Point: var x: Float32; var y: Float32
alignment2 = simd_width * sizeof(dtype)
buf.prefetch[PrefetchOptions(locality=3, cache=.data, rw=.read)](idx)
keep(value); clobber_memory()
ctx = DeviceContext(); ctx.enqueue_function[kernel](grid_dim, block_dim); ctx.sync()

# DimList
dims = DimList(2, 4, 8)|DimList(Dim(), Dim(4), Dim())|DimList.create_unknown[rank]()
dims.product[length]()|product[start, end]()|all_known[length]()|contains[length](value)|into_index_list[rank]()

# Memory Ops
parallel_memcpy[dtype](dest, src, count, count_per_task, num_tasks); buf.zero()|fill(value)|tofile(path)

# Base64
b64encode(input_bytes)|b64encode(input_string); b64decode[validate=False](str); b16encode(str); b16decode(str)

# Variadics
fn sum(*args: Int) -> Int: for i in range(len(args)): total += args[i]
fn sum[*T: Intable](*args: *T) -> Int: @parameter for i in range(args.__len__()): total += Int(args[i])

# InlineArray
arr = InlineArray[Int, 3](1, 2, 3)|InlineArray[Int, 5](fill=42)|InlineArray[Int, 10](uninitialized=True)
arr.unsafe_get(idx)|unsafe_ptr()

# BitSet
bs = BitSet[128](); bs.set(idx)|clear(idx)|toggle(idx)|test(idx); len(bs); bs.union(other)|intersection(other)|difference(other)

# StringSlice
slice = StringSlice("literal")|StringSlice(*, unsafe_from_utf8: Span[UInt8])|StringSlice(*, from_utf8: Span[UInt8])|StringSlice(*, ptr: UnsafePointer[UInt8], length: Int)
slice[0:5]; slice.byte_length()|char_length()|is_codepoint_boundary(index)|split(sep)|strip()|codepoints()|as_bytes()

# Compilation
info = compile_info[func, emission_kind="asm"|"llvm"|"llvm-opt"|"object", target=_current_target()]()
get_function_name[func]()|get_linkage_name[func]()|get_type_name[type]()

# Complex
c = ComplexSIMD[dtype, size](re, im)|ComplexSIMD(*, from_interleaved: SIMD)|ComplexSIMD(*, from_deinterleaved: SIMD)
c.fma(b, c)|squared_add(c)|norm()|squared_norm()|conj(); abs(c)

# GPU MMA
mma[block_size=1](mut d: SIMD, a: SIMD, b: SIMD, c: SIMD)
load_matrix_a[m=16, n=8, k=8](ptr, tile_row, tile_col, ldm); load_matrix_b[m=16, n=8, k=8](ptr, tile_row, tile_col, ldm)
load_matrix_a_amd[m=16, n=16, k=4](ptr, tile_row, tile_col, ldm); load_matrix_b_amd[m=16, n=16, k=4](ptr, tile_row, tile_col, ldm)
load_matrix_a_amd_rdna16x16x16(ptr, tile_row, tile_col, ldm); load_matrix_b_amd_rdna16x16x16(ptr, tile_row, tile_col, ldm)
store_matrix_d[dtype, m, n, k](ptr, d: SIMD[dtype,4], tile_row, tile_col, ldm)

# WGMMA
wgmma_async[m, n, k, c_dtype, width, a_type, b_type, accum_type=c_dtype, layout_a="row", layout_b="col", scale_d=1, scale_a=1, scale_b=1](mat_a_desc, mat_b_desc, c_reg)
desc = WGMMADescriptor[dtype].create[stride_byte_offset, leading_byte_offset, swizzle_mode=SWIZZLE_NONE](smem_ptr)
wgmma_fence_aligned(); wgmma_commit_group_sync(); wgmma_wait_group_sync[group=0]()
ld_matrix[dtype, simd_width, transpose=False](ptr); st_matrix[dtype, simd_width, transpose=False](ptr, d)
tc_reduce[in_type, simd_width, out_type](val); tc_reduce_gevm_4x[out_type, in_type, simd_width](val); tc_reduce_gevm_8x[out_type, in_type, simd_width](val1, val2)

# FP8 AMD
get_amd_fp8_dtype(); get_amd_bf8_dtype()

# Blackwell
tcgen05_alloc[cta_group](ptr_tmem_addr, num_cols); tcgen05_dealloc[cta_group](tmem_addr, num_cols)
tcgen05_cp[cta_group, datapaths, bits, src_fmt="", dst_fmt="", multicast=""](tmem_addr, s_desc)
tcgen05_ld[datapaths, bits, repeat, dtype, pack, width](tmem_addr); tcgen05_st[dtype, width, datapaths, bits, repeat, pack](tmem_addr, data)
tcgen05_fence_before()|fence_after()|load_wait()|store_wait()|release_allocation_lock[cta_group]()

inst_desc = UMMAInsDescriptor[KIND_TF32|KIND_F16|KIND_F8F6F4|KIND_I8].create[d_type, a_type, b_type, output_shape, transpose_a=False, transpose_b=True]()
mma[kind, cta_group=1, c_scale=1](a_desc, b_desc, c_tmem, inst_desc)
mma_arrive[cta_group=1](mbar_ptr)|mma_arrive_multicast[cta_group=1](mbar_ptr, cta_mask)

# DeviceContext
ctx = DeviceContext(device_id=0, api="cuda"|"hip"); ctx.name()|api()|id()
buf = ctx.enqueue_create_buffer[dtype](size)|create_buffer_sync[dtype](size)
host_buf = ctx.enqueue_create_host_buffer[dtype](size)
sub_buf = buf.create_sub_buffer[view_type](offset, size)
dst_buf.enqueue_copy_to(src_buf)|enqueue_copy_from(src_buf)|enqueue_fill(val)|reassign_ownership_to(ctx)
ptr = buf.unsafe_ptr()|take_ptr(); host_buf[idx]|host_buf[idx] = val

ctx.enqueue_function[kernel](*args, grid_dim, block_dim, cluster_dim=None, shared_mem_bytes=None, attributes=List(), constant_memory=List())
compiled = ctx.compile_function[kernel](dump_asm=False, dump_llvm=False, target=default_device_info.target(), compile_options=default_compile_options, _dump_sass=False, _ptxas_info_verbose=False)
ctx.enqueue_function(compiled, *args, grid_dim, block_dim)
ctx.enqueue_function_checked[kernel, kernel](*args, grid_dim, block_dim)
ext_func = ctx.load_function[func_signature](function_name, asm)

stream = ctx.create_stream(blocking=True, priority=Int); ctx.stream_priority_range()
event = ctx.create_event[blocking_sync=False, disable_timing=True, interprocess=False]()
stream.enqueue_wait_for(event)|record_event(event)|synchronize(); event.synchronize(); ctx.synchronize()|enqueue_wait_for(other_ctx)

ctx.get_attribute(DeviceAttribute.MAX_THREADS_PER_BLOCK)|get_memory_info()|get_api_version()|is_compatible()
ctx1.can_access(ctx2)|enable_peer_access(ctx2); DeviceContext.enable_all_peer_access()|supports_multicast()|number_of_devices(api)

ctx.execution_time[func](num_iters); kernel_func.get_attribute(Attribute.NUM_REGS)|occupancy_max_active_blocks_per_multiprocessor(block_size, shared_mem)
ctx.compile_function[kernel](func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(val)|PREFERRED_SHARED_MEMORY_CARVEOUT(val)|CACHE_MODE_CA(val))
attrs.append(LaunchAttribute.COOPERATIVE()|PROGRAMMATIC_STREAM_SERIALIZATION()|LAUNCH_MEMORY_SYNC_DOMAIN(...))

# GPUInfo
info = GPUInfo.from_name["sm_80"]()|from_target[target](); ctx.default_device_info
info.name|vendor|api|arch_name|compute|sm_count|warp_size|threads_per_multiprocessor|shared_memory_per_multiprocessor|max_registers_per_block|max_thread_block_size

# Architectures
NvidiaMaxwellFamily, NvidiaPascalFamily, NvidiaTuringFamily, NvidiaAmpereDatacenterFamily, NvidiaAmpereWorkstationFamily, NvidiaAdaFamily, NvidiaHopperFamily, NvidiaBlackwellFamily
AMDCDNA3Family, AMDCDNA4Family, AMDRDNAFamily, AppleMetalFamily

# GPUs
GTX970, GTX1060, GTX1080Ti, RTX2060, RTX3090, RTX4090, RTX5090, TeslaP100, A10, A100, L4, H100, B100, B200, OrinNano, JetsonThor, DGXSpark
MI300X, MI355X, Radeon6900, Radeon7600, Radeon7800, Radeon7900, Radeon780m, Radeon8060s, Radeon860m, Radeon880m, Radeon9060, Radeon9070
MetalM1, MetalM2, MetalM3, MetalM4

# Dim
d = Dim(x)|Dim(x, y)|Dim(x, y, z)|Dim((x, y, z)); d.x()|y()|z(); d[0]|[1]|[2]

# TMA Tiles
tile = create_tma_tile[*tile_sizes, swizzle_mode=SWIZZLE_NONE](ctx, tensor)|create_tma_tile[dtype, rank, tile_shape, is_k_major=True, swizzle_mode](ctx, tensor)
tile = create_nested_tma_tile[dtype, tile_m, tile_n, swizzle_mode, is_k_major](ctx, tensor)|create_tma_tile_template[dtype, rank, tile_shape, is_k_major, swizzle_mode]()
tile.prefetch_descriptor()|async_copy[cta_group](dst, barrier, coords)|async_copy_3d[cta_group](dst, barrier, coords)
tile.async_multicast_load[cta_group](dst, barrier, coords, mask)|async_multicast_load_partitioned[tma_rows, tma_load_size](dst, barrier, rank, coords, mask)
tile.async_store(src, coords)|async_reduce[reduction_kind](src, coords)|commit_group()|wait_group[n=0]()
tile.smem_tensormap_init(smem_descriptor_ptr)|replace_tensormap_global_address_in_gmem[dtype](src_ptr)
tile.replace_tensormap_global_address_in_shared_mem[dtype](smem_descriptor_ptr, src_ptr)
tile.replace_tensormap_global_dim_strides_in_shared_mem[dtype, only_update_dim_0, rank](smem_descriptor_ptr, dims, strides)
tile.tensormap_fence_acquire()|tensormap_fence_release()|tensormap_cp_fence_release(smem_descriptor_ptr)

# Matmul
config = MatmulConfig[a_type, b_type, c_type, transpose_b](block_m, block_n, block_k, warp_m, warp_n, pipeline_stages, k_group_size)
batched_matmul_kernel_gpu[c_type, a_type, b_type, layout_c, layout_a, layout_b, transpose_b, config, elementwise_lambda_fn](c_tensor, a_tensor, b_tensor, m, n, k)
matmul[transpose_b=False, b_packed=False, elementwise_lambda_fn=None, saturated_vnni=False](c, a, b, kernel_type_m, num_threads=-1)

# FP8 Quantization
quantize_dynamic_scaled_fp8[out_dtype, in_dtype, scales_dtype, input_shape, group_size_or_per_token](scaled_output, scales, input, scale_ub, ctx)
batched_quantize_dynamic_scaled_fp8[out_dtype, in_dtype, scales_dtype, group_size_or_per_token](scaled_output, scales, input, scale_ub, ctx)
quantize_static_scaled_fp8[out_dtype, in_dtype, scale_is_inverted=True](out_buffer, in_buffer, scale, context)
matmul_dynamic_scaled_fp8[c_type, a_type, b_type, a_scales_type, b_scales_type, input_scale_granularity, weight_scale_granularity, m_scale_granularity, n_scale_granularity, k_scale_granularity, transpose_b=False](c, a, b, a_scales, b_scales, ctx)
convert_e4m3fn_to_e4m3fnuz(input_buffer, output_buffer, context)

# CPU Intrinsics
init_intel_amx(); tile = __tile[rows, cols, dtype]()
result = dot_i8_to_i32_x86[width](src, a, b)|dot_i8_to_i32_saturated_x86[width](src, a, b)|dot_i8_to_i32_AVX2[width](src, a, b)
result = dot_i16_to_i32_x86[width](src, a, b)|dot_i16_to_i32_AVX2[width](src, a, b)
fma16/fma32/fma64/mac16(gpr); ldx/ldy/ldz/stx/sty/stz/extrx/extry(gpr)

# Grouped Matmul
grouped_matmul[c_type, c_shape, a_type, a_shape, b_type, b_shape, elementwise_lambda_fn=None](c, a, b, a_offsets, expert_ids, max_tokens_per_expert, num_active_experts, ctx)
grouped_matmul_sm100[c_type, c_shape, a_type, a_shape, b_type, b_shape, transpose_b=True, mma_shape, block_tile_shape, elementwise_lambda_fn=None](c, a, a_offsets, max_tokens_per_expert, b, expert_ids, num_active_experts, ctx)
grouped_matmul_dynamic_scaled_fp8[c_type, a_type, b_type, a_scales_type, b_scales_type, input_scale_granularity, weight_scale_granularity, m_scale_granularity, n_scale_granularity, k_scale_granularity, transpose_b=False](c, a, b, a_scales, b_scales, a_offsets, expert_ids, max_tokens_per_expert, num_active_experts, ctx)

# Batched Ops
batched_matmul[rank, a_type, b_type, c_type, transpose_a, transpose_b, elementwise_epilogue_fn=None, saturated_vnni=False, single_thread_blocking_override=False](c_buf, a_buf, b_buf, context)
batched_matmul_dynamic_scaled_fp8[c_type, a_type, b_type, a_scales_type, b_scales_type, input_scale_granularity, weight_scale_granularity, m_scale_granularity, n_scale_granularity, k_scale_granularity, transpose_b=False](c, a, b, a_scales, b_scales, ctx)

# GEMV
gemv_gpu[transpose_b=False, elementwise_lambda_fn=None](c, a, b, ctx)
gemv_split_k[c_type, a_type, b_type, c_layout, a_layout, b_layout, simd_width, tile_m, tile_n, num_threads, elementwise_lambda_fn=None](output, act, weight, m, n, k)

# Dual GEMM
dual_gemm[c_type, c_shape, a_type, a_shape, b_type, b_shape, transpose_b, binary_lambda_fn=swilu, config=None, elementwise_lambda_fn=None](c, a, b0, b1, ctx)
multistage_dual_gemm[c_type, c_layout, a_type, a_layout, b_type, b_layout, transpose_b, config, binary_lambda_fn=swilu, elementwise_lambda_fn=None](c, a, b0, b1, ctx)

# Distributed
matmul_allreduce[ngpus, partition_dim, outputs_lambda, a_dtype, b_dtype, out_dtype, a_static_shape, b_static_shape, c_static_shape, out_static_shape, overlap_with_dpl=True](a_buffers, b_buffers, c_temp_buffers, output_buffers, rank_sigs, ctxs, num_partitions)

# Thread Hierarchy
thread_idx.x|y|z, block_idx.x|y|z, block_dim.x|y|z, grid_dim.x|y|z, global_idx.x|y|z
cluster_idx.x|y|z, cluster_dim.x|y|z, block_id_in_cluster.x|y|z, block_rank_in_cluster(), lane_id(), warp_id(), sm_id()

# Target
is_gpu[target]()|is_gpu(target)|is_cpu[target]()|is_valid_target[target]()

# Memory Operations
val = load[dtype, width=1, read_only=False, prefetch_size=None, cache_policy=ALWAYS|GLOBAL|STREAMING|VOLATILE|LAST_USE|WRITE_BACK|WRITE_THROUGH|WORKGROUP, eviction_policy=EVICT_FIRST|EVICT_LAST|EVICT_NORMAL|NO_ALLOCATE, alignment](ptr)
val = load_relaxed[dtype](ptr, scope=THREAD|WARP|BLOCK|CLUSTER|GPU|SYSTEM)|load_acquire[dtype](ptr, scope)|load_volatile[dtype](ptr)
store_relaxed[dtype](ptr, value, scope)|store_release[dtype](ptr, value, scope)|store_volatile[dtype](ptr, value)

async_copy[dtype, size, fill=None, bypass_L1_16B=True, l2_prefetch=None, eviction_policy](src_global, dst_shared, src_size, predicate=False)
async_copy_commit_group()|async_copy_wait_group(n)|async_copy_wait_all()

desc = create_tma_descriptor[dtype, rank, swizzle_mode=SWIZZLE_NONE](global_buf, global_shape, global_strides, shared_mem_shape)
cp_async_bulk_tensor_shared_cluster_global[dst_type, mbr_type, rank, cta_group=1](dst_mem_shared, tma_descriptor, mem_bar, coords)
cp_async_bulk_tensor_shared_cluster_global_multicast[...](..., multicast_mask)
cp_async_bulk_tensor_global_shared_cta[src_type, rank, eviction_policy](src_mem_shared, tma_descriptor, coords)
cp_async_bulk_tensor_reduce[src_type, rank, reduction_kind, eviction_policy](src_mem_shared, tma_descriptor, coords)
cp_async_bulk_commit_group()|cp_async_bulk_wait_group[n, read=True]()

# Warp Ops
val = shuffle_idx[dtype, simd_width](val, offset)|shuffle_idx[dtype, simd_width](mask, val, offset)
val = shuffle_up[dtype, simd_width](val, offset)|shuffle_up[dtype, simd_width](mask, val, offset)
val = shuffle_down[dtype, simd_width](val, offset)|shuffle_down[dtype, simd_width](mask, val, offset)
val = shuffle_xor[dtype, simd_width](val, offset)|shuffle_xor[dtype, simd_width](mask, val, offset)
scalar = sum(val)|max(val)|min(val); val = broadcast[dtype, width](val)
val = lane_group_sum[dtype, width, num_lanes, stride=1](val)|lane_group_max[dtype, width, num_lanes, stride=1](val)|lane_group_min[dtype, width, num_lanes, stride=1](val)
val = lane_group_sum_and_broadcast[dtype, width, num_lanes, stride=1](val)|lane_group_max_and_broadcast[dtype, width, num_lanes, stride=1](val)
val = lane_group_reduce[dtype, width, shuffle, func, num_lanes, stride=1](val)
val = prefix_sum[dtype, intermediate_type=dtype, output_type=dtype, exclusive=False](x)
mask = vote[ret_type](val)

# Block Ops
val = sum[dtype, width, block_size, broadcast=True](val)|max[dtype, width, block_size, broadcast=True](val)|min[dtype, width, block_size, broadcast=True](val)
val = broadcast[dtype, width, block_size](val, src_thread=0); val = prefix_sum[dtype, block_size, exclusive=False](val)

# Sync
barrier(); syncwarp(mask=-1); named_barrier[num_threads](id=0)|named_barrier_arrive[num_threads](id=0)
mbarrier_init[type](shared_mem, num_threads); state = mbarrier_arrive[type](shared_mem); mbarrier_arrive_expect_tx_shared[type](addr, tx_count)
state = mbarrier_arrive_expect_tx_relaxed[type, scope=BLOCK, space=BLOCK](addr, tx_count)
ok = mbarrier_test_wait[type](shared_mem, state); mbarrier_try_wait_parity_shared[type](addr, phase, ticks)
async_copy_arrive[type, address_space](address)
cluster_arrive()|cluster_arrive_relaxed()|cluster_wait()|cluster_sync()|cluster_sync_relaxed()|cluster_sync_acquire()|cluster_sync_release()
s_waitcnt[vmcnt, expcnt, lgkmcnt]()|s_waitcnt_barrier[...]()
schedule_barrier(mask=NONE|ALL_ALU|VALU|SALU|MFMA|ALL_VMEM|VMEM_READ|VMEM_WRITE|ALL_DS|DS_READ|DS_WRITE|TRANS)
schedule_group_barrier(mask, size, sync_id)
launch_dependent_grids()|wait_on_dependent_grids()

# AMD Buffer
buf = AMDBufferResource.__init__[dtype](gds_ptr, num_records)
val = buf.load[dtype, width, cache_policy](vector_offset, scalar_offset=0)|store[dtype, width, cache_policy](vector_offset, val, scalar_offset=0)
buf.load_to_lds[dtype, width, cache_policy](vector_offset, shared_ptr, scalar_offset=0)

# Intrinsics
val = byte_permute(a, b, c)|lop[lut](a, b, c)|mulhi(a, b)|mulwide(a, b)
val = permlane_shuffle[dtype, simd_width, stride](val)|permlane_swap[dtype, stride](val1, val2)
val = ds_read_tr16_b64[dtype](shared_ptr)
warpgroup_reg_alloc[count]()|warpgroup_reg_dealloc[count](); threadfence[scope=GPU]()

# Random
rng = Random[rounds=10](seed=0, subsequence=0, offset=0); val = rng.step()|step_uniform()
nrng = NormalRandom[rounds=10](seed=0, subsequence=0, offset=0); val = nrng.step_normal(mean=0, stddev=1)

# Utils
ptr = external_memory[dtype, address_space, alignment, name]()
with ProfileBlock[enabled=False]("name")

# Semaphore
sem = Semaphore(lock, thread_id); sem.fetch()|state()|wait(status=0)|release(status=0)
nbs = NamedBarrierSemaphore[thread_count, id_offset, max_num_barriers]
nbs.wait_eq(id, status=0)|wait_lt(id, count=0)|arrive_set(id, status=0)

# Hash
hash[T, HasherType=AHasher[0]](hashable)|hash[HasherType](bytes, n)

# IO
fh = FileHandle(path, mode="r"|"w"|"rw"); data = fh.read(size=-1)|read[dtype, origin](buffer)|read_bytes(size=-1)
pos = fh.seek(offset, whence=0); fh.write_bytes(bytes)|write[*Ts](*args)|close()
fd = FileDescriptor(value=1); fd.write_bytes(bytes)|read_bytes(buffer)|write[*Ts](*args); ok = fd.isatty()
fh = open[PathLike](path, mode); s = input(prompt=""); print[*Ts](*values, sep=" ", end="\n", flush=False, file=FileDescriptor(1))

# Iterators
enumerate[IterableType](ref iterable, start=0); zip(ref iterable_a, ref iterable_b)
map[IterableType, ResultType, function](ref iterable); count(start=0, step=1); repeat[ElementType](element, times)
product(ref iterable_a, ref iterable_b)

# Logger
logger = Logger[level=Level.NOTSET|TRACE|DEBUG|INFO|WARNING|ERROR|CRITICAL](fd, prefix="", source_location=False)
logger.trace|debug|info|warning|error|critical[*Ts](*values, sep=" ", end="\n")

# Math
val = ceil[T](value)|floor[T](value)|trunc[T](value)|ceildiv[T](numerator, denominator)
val = align_up|align_down(value, alignment)|clamp(val, lower_bound, upper_bound)
val = copysign[dtype, width](magnitude, sign)|acos|asin|atan[dtype, width](x)|atan2[dtype, width](y, x)
val = acosh|asinh|atanh[dtype, width](x)|cbrt[dtype, width](x)
pi=3.14159265, tau=6.28318531, e=2.71828182, log2e=1.44269504

# Constraints
Memory: Coalesced access. TMA: rank 1-5, tile boundaries, swizzle 32B/64B/128B. Async copy: 4,8,16 bytes. L2 prefetch: 64,128,256 bytes.
Tensor Core: NVIDIA 16x8x8, AMD CDNA 16x16x4, AMD RDNA 16x16x16 (Wave32)
WGMMA: (m*n//128)*sizeof(accum)==width*sizeof(c_dtype). Descriptor: 16-byte aligned (4 LSBs ignored). Fence required. Row-major A, column-major B optimal.
Data: FP8 (SM89+/CDNA4+/RDNA4+), TF32 (SM80+ NVIDIA), BF16 (SM80+/CDNA3+), INT8 MMA (AMD CDNA/RDNA)
Arch: Warp 32 (NVIDIA/RDNA), Wave 64 (CDNA). Max threads/block: 1024-2048. Shared mem: 32-233KB. Cluster: Hopper+ max 8 blocks. Named barriers: max 16 (NVIDIA).
Sync: barrier ~100 cycles, warp shuffle no overhead, cluster > block, TMA requires fence
Buffers: HostBuffer (pinned, frequent CPUâ†"GPU), DeviceBuffer (GPU-only), sub-buffers (shared memory). Peer access: enable both directions, not symmetric
Perf: Pre-compile removes 50-500ns. disable_timing=False adds overhead. Warp shuffle > shared memory for small data.
WGMMADescriptor (64-bit): [0-13] base (4 LSBs ignored), [16-29] leading, [32-45] stride, [49-51] matrix base, [62-63] swizzle
MMASmemDescriptor (64-bit): [0-13] base (4 LSBs ignored), [16-29] LBO, [32-45] SBO, [46-48] 0b001, [49-51] matrix base, [52] stride mode, [61-63] swizzle
UTF-8: len(str)=bytes. char_length()=codepoints. Whitespace: ASCII " \t\n\v\f\r\x1c\x1d\x1e". Valid: 0-0xD7FF, 0xE000-0x10FFFF (excludes surrogates).
Compilation: Type check needs function twice (temporary). Capturing needs annotation. PTX version must match CUDA driver. SASS needs CUDA Toolkit (NVIDIA).
Collections: KeyElement=Copyable & Movable & Hashable & EqualityComparable. IntervalElement=Copyable & Movable & Comparable & Intable & Writable & __sub__.
VariadicList: homogeneous, runtime indexing. VariadicPack: heterogeneous, compile-time indexing.
String SSO: inline <=23 bytes (64-bit), no heap. Dict/Set capacity: power of 2, min 8. BitSet size: compile-time power of 2, >=8.
Unsafe: no bounds/null checks, undefined behavior on violation. Value semantics: assignment deep copies List/String/Dict/Set.
Codepoint range: 0-0xD7FF, 0xE000-0x10FFFF (excludes surrogates). NEVER use localStorage/sessionStorage in artifacts - use React state/JS variables only.
