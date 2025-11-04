```mojo
from random import rand

from algorithm import sum
from benchmark import Unit, benchmark, keep
from buffer import NDBuffer
from python import Python

# Change these numbers to reduce on different sizes
alias size_small: Int = 1 << 21
alias size_large: Int = 1 << 27

# Datatype for Tensor/Array
alias type = DType.float32
alias scalar = Scalar[type]


# Use the https://en.wikipedia.org/wiki/Kahan_summation_algorithm
# Simple summation of the array elements
fn naive_reduce_sum[
    size: Int
](buffer: NDBuffer[type, 1, _, size]) raises -> scalar:
    var my_sum: scalar = 0
    var c: scalar = 0
    for i in range(buffer.size()):
        var y = buffer[i] - c
        var t = my_sum + y
        c = (t - my_sum) - y
        my_sum = t
    return my_sum


fn stdlib_reduce_sum[
    size: Int
](array: NDBuffer[type, 1, _, size]) raises -> scalar:
    var my_sum = sum(array)
    return my_sum


def pretty_print(name: String, elements: Int, time: Float64):
    py = Python.import_module("builtins")
    py.print(
        py.str("{:<16} {:>11,} {:>8.2f}ms").format(
            name + " elements:", elements, time
        )
    )


fn bench[
    func: fn[size: Int] (buffer: NDBuffer[type, 1, _, size]) raises -> scalar,
    size: Int,
    name: String,
](buffer: NDBuffer[type, 1, _, size]) raises:
    @parameter
    fn runner() raises:
        var result = func[size](buffer)
        keep(result)

    var ms = benchmark.run[runner](max_runtime_secs=0.5).mean(Unit.ms)
    pretty_print(name, size, ms)


def main():
    print(
        "Sum all values in a small array and large array\n"
        "Shows algorithm.sum from stdlib with much better performance\n"
    )
    # Allocate and randomize data, then create two buffers
    var ptr_small = UnsafePointer[Scalar[type]].alloc(size_small)
    var ptr_large = UnsafePointer[Scalar[type]].alloc(size_large)

    rand(ptr_small, size_small)
    rand(ptr_large, size_large)

    var buffer_small = NDBuffer[type, 1, _, size_small](ptr_small)
    var buffer_large = NDBuffer[type, 1, _, size_large](ptr_large)

    bench[naive_reduce_sum, size_small, "naive"](buffer_small)
    bench[naive_reduce_sum, size_large, "naive"](buffer_large)
    bench[stdlib_reduce_sum, size_small, "stdlib"](buffer_small)
    bench[stdlib_reduce_sum, size_large, "stdlib"](buffer_large)

    ptr_small.free()
    ptr_large.free()
```

```mojo
from layout import IntTuple, Layout, print_layout
from layout.layout import (
    blocked_product,
    make_layout,
    make_ordered_layout,
    tile_to_shape,
    zipped_divide,
)


fn use_layout_constructor():
    print("layout constructor")
    var tiled_layout = Layout(
        [[3, 2], [2, 5]],  # shape
        [[1, 6], [3, 12]],  # strides
    )
    print_layout(tiled_layout)
    print()


fn use_tile_to_shape():
    print("tile to shape")
    var tts = tile_to_shape(Layout.col_major(3, 2), [6, 10])
    print_layout(tts)
    print()


fn use_blocked_product():
    print("blocked product")
    # Define 2x3 tile
    var tile = Layout.col_major(3, 2)
    # Define a 2x5 tiler
    var tiler = Layout.col_major(2, 5)
    var blocked = blocked_product(tile, tiler)

    print("Tile:")
    print_layout(tile)
    print("\nTiler:")
    print_layout(tiler)
    print("\nTiled layout:")
    print(blocked)
    print()


fn use_make_ordered_layout():
    print("make ordered layout")
    var ordered = make_ordered_layout(
        [[3, 2], [2, 5]],  # shape
        [[0, 2], [1, 3]],  # order
    )
    print(ordered)


fn use_make_layout():
    print("make layout")
    var layout1 = Layout([2, 3], [3, 1])
    var layout2 = Layout([4, 5], [5, 1])
    var combined = make_layout(layout1, layout2)
    print_layout(combined)


fn use_zipped_divide():
    # from layout import Layout, IntTuple
    # from layout.layout import zipped_divide
    print("zipped divide")
    # Create layouts
    var base = Layout.row_major(6, 8)
    var pattern = Layout([2, 2])
    var result = zipped_divide(base, pattern)
    print_layout(result)


def main():
    use_layout_constructor()
    use_tile_to_shape()
    use_blocked_product()
    use_make_ordered_layout()
    use_make_layout()
    use_zipped_divide()

```

```mojo
from math import sqrt


@register_passable("trivial")
struct Complex(
    Boolable,
    EqualityComparable,
    ImplicitlyCopyable,
    Movable,
    Representable,
    Stringable,
    Writable,
):
    """Represents a complex value.

    The struct provides basic methods for manipulating complex values.
    """

    # ===-------------------------------------------------------------------===#
    # Fields
    # ===-------------------------------------------------------------------===#

    var re: Float64
    var im: Float64

    # ===-------------------------------------------------------------------===#
    # Initializers
    # ===-------------------------------------------------------------------===#

    @implicit
    fn __init__(out self, re: Float64, im: Float64 = 0.0):
        self.re = re
        self.im = im

    @implicit
    fn __init__(out self, re: IntLiteral):
        self = Self(Float64(re))

    # ===-------------------------------------------------------------------===#
    # Trait implementations
    # ===-------------------------------------------------------------------===#

    fn __repr__(self) -> String:
        return String("Complex(re = ", self.re, ", im = ", self.im, ")")

    fn __str__(self) -> String:
        return String.write(self)

    fn write_to(self, mut writer: Some[Writer]):
        writer.write("(", self.re)
        if self.im < 0:
            writer.write(" - ", -self.im)
        else:
            writer.write(" + ", self.im)
        writer.write("i)")

    fn __bool__(self) -> Bool:
        return self != 0

    # ===-------------------------------------------------------------------===#
    # Indexing
    # ===-------------------------------------------------------------------===#

    fn __getitem__[idx: Int](ref self) -> ref [self] Float64:
        constrained[idx in (0, 1), "idx must be 0 or 1"]()

        @parameter
        if idx == 0:
            var p = UnsafePointer(to=self.re).unsafe_origin_cast[
                origin_of(self)
            ]()
            return p[]
        else:
            var p = UnsafePointer(to=self.im).unsafe_origin_cast[
                origin_of(self)
            ]()
            return p[]

    # ===-------------------------------------------------------------------===#
    # Unary arithmetic operator dunders
    # ===-------------------------------------------------------------------===#

    fn __neg__(self) -> Self:
        return Self(-self.re, -self.im)

    fn __pos__(self) -> Self:
        return self

    # ===-------------------------------------------------------------------===#
    # Binary arithmetic operator dunders
    # ===-------------------------------------------------------------------===#

    fn __add__(self, rhs: Self) -> Self:
        return Self(self.re + rhs.re, self.im + rhs.im)

    fn __radd__(self, lhs: Float64) -> Self:
        return self + lhs

    fn __iadd__(mut self, rhs: Self):
        self = self + rhs

    fn __sub__(self, rhs: Self) -> Self:
        return Self(self.re - rhs.re, self.im - rhs.im)

    fn __rsub__(self, lhs: Float64) -> Self:
        return Self(lhs) - self

    fn __isub__(mut self, rhs: Self):
        self = self - rhs

    fn __mul__(self, rhs: Self) -> Self:
        return Self(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )

    fn __rmul__(self, lhs: Float64) -> Self:
        return self * lhs

    fn __imul__(mut self, rhs: Self):
        self = self * rhs

    fn __truediv__(self, rhs: Self) -> Self:
        denom = rhs.squared_norm()
        return Self(
            (self.re * rhs.re + self.im * rhs.im) / denom,
            (self.im * rhs.re - self.re * rhs.im) / denom,
        )

    fn __rtruediv__(self, lhs: Float64) -> Self:
        return Self(lhs) / self

    fn __itruediv__(mut self, rhs: Self):
        self = self / rhs

    # ===-------------------------------------------------------------------===#
    # Equality comparison operator dunders
    # ===-------------------------------------------------------------------===#

    fn __eq__(self, other: Self) -> Bool:
        return self.re == other.re and self.im == other.im

    fn __ne__(self, other: Self) -> Bool:
        return not self == other

    # ===-------------------------------------------------------------------===#
    # Methods
    # ===-------------------------------------------------------------------===#

    fn squared_norm(self) -> Float64:
        return self.re * self.re + self.im * self.im

    fn norm(self) -> Float64:
        return sqrt(self.squared_norm())
```

```mojo
from math import iota
from sys import num_physical_cores, simd_width_of

import benchmark
from algorithm import parallelize, vectorize
from complex import ComplexSIMD

alias float_type = DType.float32
alias int_type = DType.int32
alias simd_width = 2 * simd_width_of[float_type]()
alias unit = benchmark.Unit.ms

alias cols = 960
alias rows = 960
alias MAX_ITERS = 200

alias min_x = -2.0
alias max_x = 0.6
alias min_y = -1.5
alias max_y = 1.5


struct Matrix[dtype: DType, rows: Int, cols: Int]:
    var data: UnsafePointer[Scalar[dtype]]

    fn __init__(out self):
        self.data = UnsafePointer[Scalar[dtype]].alloc(rows * cols)

    fn store[nelts: Int](self, row: Int, col: Int, val: SIMD[dtype, nelts]):
        self.data.store(row * cols + col, val)


fn mandelbrot_kernel_SIMD[
    simd_width: Int
](c: ComplexSIMD[float_type, simd_width]) -> SIMD[int_type, simd_width]:
    """A vectorized implementation of the inner mandelbrot computation."""
    var cx = c.re
    var cy = c.im
    var x = SIMD[float_type, simd_width](0)
    var y = SIMD[float_type, simd_width](0)
    var iters = SIMD[int_type, simd_width](0)
    var t = SIMD[DType.bool, simd_width](fill=True)

    for _ in range(MAX_ITERS):
        if not any(t):
            break
        var y2 = y * y
        y = x.fma(y + y, cy)
        t = x.fma(x, y2).le(4)
        x = x.fma(x, cx - y2)
        iters = t.select(iters + 1, iters)
    return iters


def main():
    var matrix = Matrix[int_type, rows, cols]()

    @parameter
    fn worker(row: Int):
        alias scale_x = (max_x - min_x) / cols
        alias scale_y = (max_y - min_y) / rows

        @parameter
        fn compute_vector[simd_width: Int](col: Int):
            """Each time we operate on a `simd_width` vector of pixels."""
            var cx = min_x + (col + iota[float_type, simd_width]()) * scale_x
            var cy = min_y + row * SIMD[float_type, simd_width](scale_y)
            var c = ComplexSIMD[float_type, simd_width](cx, cy)
            matrix.store(row, col, mandelbrot_kernel_SIMD(c))

        # Vectorize the call to compute_vector with a chunk of pixels.
        vectorize[compute_vector, simd_width, size=cols]()

    @parameter
    fn bench():
        for row in range(rows):
            worker(row)

    @parameter
    fn bench_parallel():
        parallelize[worker](rows, rows)

    print("Number of physical cores:", num_physical_cores())

    var vectorized = benchmark.run[bench]().mean(unit)
    print("Vectorized:", vectorized, unit)
    var parallelized = benchmark.run[bench_parallel]().mean(unit)
    print("Parallelized:", parallelized, unit)

    print("Parallel speedup:", vectorized / parallelized)

    matrix.data.free()
```

```mojo
"""
The code below computes the attention score for a tile of size BN x BD.
It follows the exact arithmetic as described in the FlashAttention-2 paper
(https://arxiv.org/pdf/2307.08691). The variable names in this program
reflect the variable names in the algorithms from the paper.

Here, the following tensors are Q for the query,
K for the key, V for the value, and O for the output.

       Q            K               V
  +----D----+  +----D----+   +--+--BD--+---+
  |         |  |.........|   |  |......|   |
  |         |  |.........|   |  |......|   |
  +---------+  |.........|   |  |......|   |
  |.........|  |.........|   |  |......|   |
  BN........|  N.........|   N  |......|   |
  |.........|  |.........|   |  |......|   |
  +---------+  |.........|   |  |......|   |
  |         |  |.........|   |  |......|   |
  |         |  |.........|   |  |......|   |
  |         |  |.........|   |  |......|   |
  +---------+  +---------+   +--+------+---+

The main trick is in the softmax computation.
As the paper says, S and P are intermediate values.

Let S = Q * K^T  ∈ R^{N, D}
    P = Softmax(S) ∈ R^{N, D}
The attention score is O = P * V ∈ R^{N, D}.

One way to think about this is to consider what happens if we
split the dimensions N in  K, and Q into two tiles: K_1 and K_2, V_1 and V_2.
Then we can incrementally compute the output as follows:
  S_1 = Q * K_1, S_2 = Q * K_2
  O_i = O_{i-1} * renormalization_factor + softmax(S_i) * V_i

This allows for the incremental computation of softmax(S_i) * V_i,
leading to the final output.
"""


from math import exp

from compiler import register
from gpu.host import DeviceContext
from gpu import block_idx
from gpu.memory import AddressSpace
from gpu.sync import barrier
from layout import Layout, LayoutTensor
from layout.math import max, sum
from layout.tensor_core import TensorCore
from runtime.asyncrt import DeviceContextPtr
from tensor import InputTensor, OutputTensor

from utils import Index


@register("modular_ops::fused_attention_custom")
struct FusedAttention:
    """Registers the `fused_attention_custom` op, allowing python to use it from the `max`
    package.
    """

    @staticmethod
    fn execute[
        dtype: DType,
        rank: Int,
        //,  # Forces the previous two params to be inferred from the args
        BN: Int,  # Dimension of blocks to split Q into
        BD: Int,  # Dimension of blocks to split K, V into
        target: StaticString,  # "cpu" or "gpu"
    ](
        output: OutputTensor[dtype=dtype, rank=rank],
        query: InputTensor[dtype=dtype, rank=rank],
        key: InputTensor[dtype=dtype, rank=rank],
        value: InputTensor[dtype=dtype, rank=rank],
        ctx: DeviceContextPtr,
    ) raises:
        constrained[rank == 2, "rank must be 2"]()

        # Query tensor
        Q = query.to_layout_tensor()
        # Key tensor
        K = key.to_layout_tensor()
        # Value tensor
        V = value.to_layout_tensor()
        # Attention output tensor
        O = output.to_layout_tensor()

        @parameter
        if target == "cpu":
            print("Running on CPU")
            fused_attention_cpu[BN, BD](Q, K, V, O)
        else:
            dev_ctx = ctx.get_device_context()
            print("Running on GPU")
            fused_attention_gpu[BN, BD](dev_ctx, Q, K, V, O)


# CustomOpLibrary does not support names with '::' in them currently. Create
# a simple alias so the whisper example works.
@register("fused_attention_custom")
struct FusedAttentionAlias:
    @staticmethod
    fn execute[
        dtype: DType,
        rank: Int,
        //,  # Forces the previous two params to be inferred from the args
        BN: Int,  # Dimension of blocks to split Q into
        BD: Int,  # Dimension of blocks to split K, V into
        target: StaticString,  # "cpu" or "gpu"
    ](
        output: OutputTensor[dtype=dtype, rank=rank],
        query: InputTensor[dtype=dtype, rank=rank],
        key: InputTensor[dtype=dtype, rank=rank],
        value: InputTensor[dtype=dtype, rank=rank],
        ctx: DeviceContextPtr,
    ) raises:
        FusedAttention.execute[BN=BN, BD=BD, target=target](
            output, query, key, value, ctx
        )


@always_inline
fn matmul_b_transpose(
    lhs: LayoutTensor,
    rhs: LayoutTensor,
    out res: LayoutTensor[
        lhs.dtype,
        Layout.row_major(lhs.shape[0](), rhs.shape[0]()),
        MutableAnyOrigin,
    ],
):
    res = type_of(res).stack_allocation()

    @parameter
    for m in range(lhs.shape[0]()):

        @parameter
        for n in range(rhs.shape[0]()):
            res[m, n] = 0.0

            @parameter
            for k in range(lhs.shape[1]()):
                res[m, n] += rebind[res.element_type](
                    lhs[m, k].cast[res.dtype]()
                ) * rebind[res.element_type](rhs[n, k].cast[res.dtype]())


# The bulk of the code below implements what the papers calls
# an "online softmax", which is local to each block.
# The algorithm is described as:
#
# $$$
# m_1 = rowmax(S_1)
# l_1 = rowsum(e^(S_1-m_1))
# P_1 = diag(l_1)^-1 * e^(S_1-m_1)
# O_1 = P_1*V_1 = diag(l_1)^-1 * e^(S_1-m_1) * V_1
# m_2 = max(m_1, rowmax(S_2)) = m
# l_2 = e^(m_1-m_2) * l_1 _ rowsum(e^(S_2-m_2))
#     = rowsum(e^(S_1-m)) + rowsum(e^(S_2-m)) = ls
# P_2 = diag(l_2)^-1 * e^(S_2-m_2)
# O_2 = diag(l_1/l_2)^-1 * O_1 + (P_2 * V_2)
#     = diag(l_2)^-1 * e^(S_2-m) * V
# $$$


@always_inline
fn fused_attention_cpu[
    BN: Int, BD: Int
](
    Q: LayoutTensor,
    K: LayoutTensor,
    V: LayoutTensor,
    O: LayoutTensor[mut=True, *_, **_],
):
    alias N = K.shape[0]()
    alias D = K.shape[1]()

    @parameter
    for tile_n in range(N // BN):
        Q_tile = Q.tile[BN, D](tile_n, 0)

        @parameter
        for tile_d in range(D // BD):
            m_1 = (
                LayoutTensor[Q_tile.dtype, Layout(BN, 1), MutableAnyOrigin]
                .stack_allocation()
                .fill(Scalar[Q_tile.dtype].MIN)
            )

            l_1 = (
                LayoutTensor[Q_tile.dtype, Layout(BN, 1), MutableAnyOrigin]
                .stack_allocation()
                .fill(0)
            )

            O_i = (
                LayoutTensor[
                    Q_tile.dtype, Layout.row_major(BN, BD), MutableAnyOrigin
                ]
                .stack_allocation()
                .fill(0)
            )

            @parameter
            for tile_n_idx in range(N // BN):
                K_tile = K.tile[BN, D](tile_n_idx, 0)
                V_tile = V.tile[BN, BD](tile_n_idx, tile_d)

                S = matmul_b_transpose(Q_tile, K_tile)
                m_2 = max(m_1, rebind[type_of(m_1)](max[axis=1](S)))
                l_2 = exp(m_1 - m_2) * l_1 + sum[axis=1](exp(S - m_2))

                P = exp(S - m_2) / l_2
                O_i = O_i * (l_1 / l_2) * exp(m_1 - m_2) + matmul["cpu"](
                    P, V_tile
                )
                m_1 = m_2
                l_1 = rebind[type_of(l_1)](l_2)

            O.tile[BN, BD](tile_n, tile_d).copy_from(O_i)


@always_inline
fn matmul[
    target: StaticString,
    transpose_b: Bool = False,
](
    lhs: LayoutTensor,
    rhs: LayoutTensor,
    out res: LayoutTensor[
        lhs.dtype,
        Layout.row_major(lhs.shape[0](), rhs.shape[0]()),
        MutableAnyOrigin,
        address_space = lhs.address_space,
        element_layout = lhs.element_layout,
        layout_int_type = lhs.layout_int_type,
        linear_idx_type = lhs.linear_idx_type,
    ],
):
    res = type_of(res).stack_allocation()

    @parameter
    if target == "cpu":

        @parameter
        for m in range(lhs.shape[0]()):

            @parameter
            for n in range(rhs.shape[1]()):
                res[m, n] = 0.0

                @parameter
                for k in range(lhs.shape[1]()):
                    res[m, n] += rebind[res.element_type](
                        lhs[m, k].cast[res.dtype]()
                    ) * rebind[res.element_type](rhs[k, n].cast[res.dtype]())
    else:
        alias M = res.shape[0]()
        alias N = res.shape[1]()
        alias K = lhs.shape[1]()

        out_sram = LayoutTensor[
            res.dtype,
            Layout.row_major(M, N),
            MutableAnyOrigin,
            address_space = AddressSpace.SHARED,
        ].stack_allocation()

        alias BK = 8

        constrained[K % 8 == 0, "K needs to be a multiple of 8"]()

        mma_b_t = TensorCore[
            lhs.dtype, res.dtype, Index(M, N, BK), transpose_b
        ]()

        c_reg = mma_b_t.c_reg_tile_type.stack_allocation().fill(0)

        @parameter
        for k_i in range(K // BK):
            a_reg = mma_b_t.load_a(lhs.tile[M, BK](0, k_i))

            b_reg = mma_b_t.load_b(rhs.tile[BK, N](k_i, 0))

            @parameter
            if transpose_b:
                b_reg = rebind[type_of(b_reg)](
                    mma_b_t.load_b(rhs.tile[N, BK](0, k_i))
                )

            d_reg = mma_b_t.mma_op(a_reg, b_reg, c_reg)
            c_reg.copy_from(d_reg)
        mma_b_t.store_d(out_sram, c_reg)

        barrier()
        res.copy_from(out_sram)


fn fused_attention_kernel[
    q_dtype: DType,
    q_layout: Layout,
    k_dtype: DType,
    k_layout: Layout,
    v_dtype: DType,
    v_layout: Layout,
    o_dtype: DType,
    o_layout: Layout,
    BN: Int,
    BD: Int,
](
    Q: LayoutTensor[q_dtype, q_layout, MutableAnyOrigin],
    K: LayoutTensor[k_dtype, k_layout, MutableAnyOrigin],
    V: LayoutTensor[v_dtype, v_layout, MutableAnyOrigin],
    O: LayoutTensor[o_dtype, o_layout, MutableAnyOrigin],
):
    alias N = Q.shape[0]()
    alias D = Q.shape[1]()

    Q_tile = Q.tile[BN, D](Int(block_idx.y), 0)

    m_1 = (
        LayoutTensor[q_dtype, Layout(BN, 1), MutableAnyOrigin]
        .stack_allocation()
        .fill(Scalar[q_dtype].MIN)
    )
    l_1 = (
        LayoutTensor[q_dtype, Layout(BN, 1), MutableAnyOrigin]
        .stack_allocation()
        .fill(0)
    )
    O_i = (
        LayoutTensor[q_dtype, Layout.row_major(BN, BD), MutableAnyOrigin]
        .stack_allocation()
        .fill(0)
    )

    alias BN_1 = 8

    for tile_n_idx in range(N // BN_1):
        K_tile = K.tile[BN_1, D](tile_n_idx, 0)
        V_tile = V.tile[BN_1, BD](tile_n_idx, Int(block_idx.x))
        S = matmul["gpu", transpose_b=True](Q_tile, K_tile)
        m_2 = max(m_1, rebind[type_of(m_1)](max[axis=1](S)))
        l_2 = exp(m_1 - m_2) * l_1 + sum[axis=1](exp(S - m_2))
        P = exp(S - m_2) / l_2
        O_j = O_i * (l_1 / l_2) * exp(m_1 - m_2) + matmul["gpu"](P, V_tile)
        m_1.copy_from(m_2)
        l_1.copy_from(rebind[type_of(l_1)](l_2))
        O_i.copy_from(O_j)
    O.tile[BN, BD](Int(block_idx.y), Int(block_idx.x)).copy_from(O_i)


def fused_attention_gpu[
    BN: Int,
    BD: Int,
](
    ctx: DeviceContext,
    Q: LayoutTensor,
    K: LayoutTensor,
    V: LayoutTensor,
    mut O: LayoutTensor,
):
    alias kernel_func = fused_attention_kernel[
        Q.dtype,
        Q.layout,
        K.dtype,
        K.layout,
        V.dtype,
        V.layout,
        O.dtype,
        O.layout,
        BN,
        BD,
    ]
    ctx.enqueue_function_checked[kernel_func, kernel_func](
        Q,
        K,
        V,
        O,
        grid_dim=(Q.shape[1]() // BD, Q.shape[0]() // BN),
        block_dim=(32),
    )
```

```mojo
import compiler
from runtime.asyncrt import DeviceContextPtr
from tensor import InputTensor, OutputTensor, foreach

from utils.index import IndexList


@compiler.register("grayscale")
struct Grayscale:
    """Convert RGB image tensor to grayscale using weighted formula."""

    @staticmethod
    fn execute[
        target: StaticString,  # "cpu" or "gpu"
    ](
        img_out: OutputTensor[dtype = DType.uint8, rank=2],
        img_in: InputTensor[dtype = DType.uint8, rank=3],
        ctx: DeviceContextPtr,
    ) raises:
        """Execute grayscale conversion on the input image tensor.

        Args:
            img_out: Output tensor for grayscale image (height x width).
            img_in: Input tensor for RGB image (height x width x channels).
            ctx: Device context for execution.
        """

        @parameter
        @always_inline
        fn color_to_grayscale[
            simd_width: Int
        ](idx: IndexList[img_out.rank]) -> SIMD[DType.uint8, simd_width]:
            """Convert RGB pixel to grayscale using perceptual weighting.

            Args:
                idx: Index into the output tensor (row, col).

            Returns:
                Grayscale value as SIMD vector.
            """

            @parameter
            fn load(
                idx: IndexList[img_in.rank],
            ) -> SIMD[DType.float32, simd_width]:
                return img_in.load[simd_width](idx).cast[DType.float32]()

            var row = idx[0]
            var col = idx[1]

            # Load RGB values from input tensor
            var r = load(IndexList[3](row, col, 0))
            var g = load(IndexList[3](row, col, 1))
            var b = load(IndexList[3](row, col, 2))

            # Apply standard grayscale conversion formula
            # These weights are based on human visual perception
            var gray = 0.21 * r + 0.71 * g + 0.07 * b

            # Clamp to valid uint8 range and convert back
            return min(gray, 255).cast[DType.uint8]()

        # Execute the conversion using parallel foreach
        foreach[color_to_grayscale, target=target, simd_width=1](img_out, ctx)
```
