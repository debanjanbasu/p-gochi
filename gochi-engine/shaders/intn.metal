// Exact storage layouts implemented by this file (all multibyte host values are little-endian):
//
// intN (bits = 2, 3, or 4): each row is an independent LSB-first bit stream of
// exactly row_bytes = cols * bits / 8 bytes. Element i occupies stream bits
// [i*bits, (i+1)*bits); stream byte j contains bits [8*j, 8*j+8). Codes are
// unsigned. Each consecutive group of 64 columns has one FP16 scale and one
// FP16 bias, stored as separate row-major arrays of little-endian 16-bit
// values. The decoded weight is float(code) * scale + bias, and its dot product
// is evaluated as scale * dot(code, x) + bias * sum(x) per 64-column group.
//
// NVFP4: each row has cols_padded/2 code bytes. The even element is in the low
// nibble and the odd element in the high nibble. Nibbles are E2M1 (sign bit 3;
// magnitudes for codes 0..7 = 0, .5, 1, 1.5, 2, 3, 4, 6). Each group of 16
// columns has one E4M3 byte (sign bit 7, exponent bits 6..3 with bias 7,
// mantissa bits 2..0; subnormal exponent zero). Only columns [0, cols) are
// accumulated. The result is sum(e2m1(code) * e4m3(scale) * x) * global, where
// global is the CPU reference's amax / denom.

#include <metal_stdlib>
using namespace metal;

constant uint THREADS = 64;
constant uint INTN_GROUP = 64;
constant uint NVFP4_BLOCK = 16;
constant float E2M1_MAGNITUDES[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

// Every caller dispatches exactly 64 threads. All threads execute the same
// barriers, and the final barrier makes partial[0] visible to every thread.
inline float reduce64(threadgroup float *partial, uint tid) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = THREADS / 2; stride != 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return partial[0];
}

inline uint intn_code(device const uchar *row, uint column, uint bits) {
    const ulong bit = ulong(column) * ulong(bits);
    const uint shift = uint(bit & 7);
    uint word = uint(row[bit >> 3]);
    if (shift + bits > 8) {
        word |= uint(row[(bit >> 3) + 1]) << 8;
    }
    return (word >> shift) & ((1u << bits) - 1u);
}

inline float e2m1(uchar code) {
    const float magnitude = E2M1_MAGNITUDES[code & 7];
    return (code & 8) ? -magnitude : magnitude;
}

inline float e4m3(uchar byte) {
    const uint exponent = (byte >> 3) & 0x0f;
    const uint mantissa = byte & 0x07;
    float magnitude;
    if (exponent == 0) {
        magnitude = 0.015625f * (float(mantissa) / 8.0f);
    } else {
        magnitude = (1.0f + float(mantissa) / 8.0f) * float(1u << exponent) / 128.0f;
    }
    return (byte & 0x80) ? -magnitude : magnitude;
}

// One threadgroup per 64-element input group. This separate pass computes each
// sum once, rather than redundantly in every matrix row.
kernel void group_sum64(
    device const float *x [[buffer(0)]],
    device float *group_sums [[buffer(1)]],
    constant uint &groups [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (group >= groups) {
        return;
    }
    threadgroup float partial[THREADS];
    partial[tid] = x[group * INTN_GROUP + tid];
    const float sum = reduce64(partial, tid);
    if (tid == 0) {
        group_sums[group] = sum;
    }
}

// One row is the row-block handled by each threadgroup. Sixty-four threads
// cooperate on each 64-column group, then a threadgroup reduction forms its
// code dot product. Thread zero preserves group-order accumulation of
// scale * code_dot + bias * group_x_sum.
kernel void intn_matvec(
    device const uchar *codes [[buffer(0)]],
    device const ushort *scale_bits [[buffer(1)]],
    device const ushort *bias_bits [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *group_sums [[buffer(4)]],
    device float *output [[buffer(5)]],
    constant uint &bits [[buffer(6)]],
    constant uint &row_bytes [[buffer(7)]],
    constant uint &groups [[buffer(8)]],
    uint row_index [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    device const uchar *row = codes + ulong(row_index) * ulong(row_bytes);
    threadgroup float partial[THREADS];
    threadgroup float row_total;
    if (tid == 0) {
        row_total = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint group = 0; group < groups; ++group) {
        const uint column = group * INTN_GROUP + tid;
        const float code = float(intn_code(row, column, bits));
        partial[tid] = code * x[column];
        const float code_dot = reduce64(partial, tid);
        if (tid == 0) {
            const ulong scale_index = ulong(row_index) * ulong(groups) + ulong(group);
            const float scale = float(as_type<half>(scale_bits[scale_index]));
            const float bias = float(as_type<half>(bias_bits[scale_index]));
            row_total += scale * code_dot + bias * group_sums[group];
        }
        // Protect row_total and partial before the next group begins.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        output[row_index] = row_total;
    }
}

// One threadgroup per row. Each of the 64 threads accumulates whole 16-column
// NVFP4 blocks, then a threadgroup reduction combines the scaled block dots.
kernel void nvfp4_matvec(
    device const uchar *codes [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &cols [[buffer(4)]],
    constant uint &cols_padded [[buffer(5)]],
    constant float &global_scale [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint row_code_bytes = cols_padded / 2;
    const uint blocks_per_row = cols_padded / NVFP4_BLOCK;
    device const uchar *row_codes = codes + ulong(row) * ulong(row_code_bytes);
    device const uchar *row_scales = scales + ulong(row) * ulong(blocks_per_row);

    float local = 0.0f;
    for (uint block = tid; block < blocks_per_row; block += THREADS) {
        const uint base = block * NVFP4_BLOCK;
        if (base >= cols) {
            break;
        }
        const uint count = min(NVFP4_BLOCK, cols - base);
        float block_dot = 0.0f;
        for (uint j = 0; j < count; ++j) {
            const uint column = base + j;
            const uchar packed = row_codes[column / 2];
            const uchar nibble = (column & 1) ? (packed >> 4) : (packed & 0x0f);
            block_dot += e2m1(nibble) * x[column];
        }
        local += block_dot * e4m3(row_scales[block]);
    }

    threadgroup float partial[THREADS];
    partial[tid] = local;
    const float row_dot = reduce64(partial, tid);
    if (tid == 0) {
        output[row] = row_dot * global_scale;
    }
}
