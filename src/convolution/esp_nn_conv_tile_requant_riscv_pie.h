/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <stdint.h>
#include <stdbool.h>
#include <common_functions.h>
#include "esp_nn_vldbc_riscv_pie.h"

/*
 * Transposes 8 rows of 16 bytes in q0-q7: byte pairs (rows 2k, 2k + 1),
 * then quads, then all 8 rows. Columns 0-1, 2-3, ... 14-15 end up in
 * q0 q4 q2 q6 q1 q5 q3 q7, 8 bytes per column.
 */
#define ESP_NN_PIE_ZIP8X16 \
        "esp.vzip.8  q0, q1                  \n\t" \
        "esp.vzip.8  q2, q3                  \n\t" \
        "esp.vzip.8  q4, q5                  \n\t" \
        "esp.vzip.8  q6, q7                  \n\t" \
        "esp.vzip.16 q0, q2                  \n\t" \
        "esp.vzip.16 q1, q3                  \n\t" \
        "esp.vzip.16 q4, q6                  \n\t" \
        "esp.vzip.16 q5, q7                  \n\t" \
        "esp.vzip.32 q0, q4                  \n\t" \
        "esp.vzip.32 q2, q6                  \n\t" \
        "esp.vzip.32 q1, q5                  \n\t" \
        "esp.vzip.32 q3, q7                  \n\t"

#define TILE_RQ_LOAD(r0, r1, r2, r3, l, LS) \
        "lw     %[" #r0 "], (" #l "+0)*" #LS "(%[src]) \n\t" \
        "lw     %[" #r1 "], (" #l "+1)*" #LS "(%[src]) \n\t" \
        "lw     %[" #r2 "], (" #l "+2)*" #LS "(%[src]) \n\t" \
        "lw     %[" #r3 "], (" #l "+3)*" #LS "(%[src]) \n\t"
#define TILE_RQ_MUL(r0, r1, r2, r3) \
        "esp.addx2 %[" #r0 "], %[c2], %[" #r0 "] \n\t" \
        "esp.addx2 %[" #r1 "], %[c2], %[" #r1 "] \n\t" \
        "esp.addx2 %[" #r2 "], %[c2], %[" #r2 "] \n\t" \
        "esp.addx2 %[" #r3 "], %[c2], %[" #r3 "] \n\t" \
        "mulhsu %[" #r0 "], %[" #r0 "], %[m2] \n\t" \
        "mulhsu %[" #r1 "], %[" #r1 "], %[m2] \n\t" \
        "mulhsu %[" #r2 "], %[" #r2 "], %[m2] \n\t" \
        "mulhsu %[" #r3 "], %[" #r3 "], %[m2] \n\t"
#define TILE_RQ_STORE(r0, r1, r2, r3, l) \
        "sw     %[" #r0 "], (" #l "+0)*4(%[res]) \n\t" \
        "sw     %[" #r1 "], (" #l "+1)*4(%[res]) \n\t" \
        "sw     %[" #r2 "], (" #l "+2)*4(%[res]) \n\t" \
        "sw     %[" #r3 "], (" #l "+3)*4(%[res]) \n\t"
/* Scalar part of the tile requant: res[l] = mulhsu(2 comb + 2 src[l], 2 mult)
 * for 16 lanes, lane l at byte offset l * LS of src. Two groups of four
 * lanes are in flight, to cover the mulhsu latency. */
#define TILE_RQ_SCALAR(src_, res_, c2_, m2_, LS) do { \
    int32_t a0, a1, a2, a3, b0, b1, b2, b3; \
    asm volatile ( \
        TILE_RQ_LOAD(a0, a1, a2, a3, 0, LS) \
        TILE_RQ_MUL(a0, a1, a2, a3) \
        TILE_RQ_LOAD(b0, b1, b2, b3, 4, LS) \
        TILE_RQ_STORE(a0, a1, a2, a3, 0) \
        TILE_RQ_MUL(b0, b1, b2, b3) \
        TILE_RQ_LOAD(a0, a1, a2, a3, 8, LS) \
        TILE_RQ_STORE(b0, b1, b2, b3, 4) \
        TILE_RQ_MUL(a0, a1, a2, a3) \
        TILE_RQ_LOAD(b0, b1, b2, b3, 12, LS) \
        TILE_RQ_STORE(a0, a1, a2, a3, 8) \
        TILE_RQ_MUL(b0, b1, b2, b3) \
        TILE_RQ_STORE(b0, b1, b2, b3, 12) \
        : [a0] "=&r"(a0), [a1] "=&r"(a1), [a2] "=&r"(a2), [a3] "=&r"(a3), \
          [b0] "=&r"(b0), [b1] "=&r"(b1), [b2] "=&r"(b2), [b3] "=&r"(b3) \
        : [src] "r"(src_), [res] "r"(res_), [c2] "r"(c2_), [m2] "r"(m2_) \
        : "memory"); \
    } while (0)

/* PIE part: a = (a + 2 * (a < 0 ? -1 : 0) + rnd) >> e1, clamped, for two
 * quarters at once so that no PIE result is used by the next instruction.
 * q4 = 0, q5 = rnd. */
#define TILE_RQ_VEC2(qa, qb) \
        "esp.vld.128.ip  " #qa ", x30, 16     \n\t" \
        "esp.vld.128.ip  " #qb ", x30, 16     \n\t" \
        "esp.vcmp.lt.s32 q6, " #qa ", q4       \n\t" \
        "esp.vcmp.lt.s32 q7, " #qb ", q4       \n\t" \
        "esp.vadd.s32    " #qa ", " #qa ", q6    \n\t" \
        "esp.vadd.s32    " #qb ", " #qb ", q7    \n\t" \
        "esp.vadd.s32    " #qa ", " #qa ", q6    \n\t" \
        "esp.vadd.s32    " #qb ", " #qb ", q7    \n\t" \
        "esp.vadd.s32    " #qa ", " #qa ", q5    \n\t" \
        "esp.vadd.s32    " #qb ", " #qb ", q5    \n\t" \
        "esp.vsr.s32     " #qa ", " #qa "        \n\t" \
        "esp.vsr.s32     " #qb ", " #qb "        \n\t" \
        "esp.vsat.s32    " #qa ", " #qa ", x28, x29 \n\t" \
        "esp.vsat.s32    " #qb ", " #qb ", x28, x29 \n\t"
static inline __attribute__((always_inline))
void esp_nn_conv_requant_tile_vec(const int32_t *res, const int32_t *rnd,
                                  int32_t e1, int32_t act_min,
                                  int32_t act_max, int8_t *row)
{
    asm volatile (
        "mv     x30, %[res]                  \n\t"
        "mv     x28, %[lo]                   \n\t"
        "mv     x29, %[hi]                   \n\t"
        "mv     x31, %[e1]                   \n\t"
        "esp.movx.w.sar x31                  \n\t"
        "mv     x31, %[rnd]                  \n\t"
        "esp.vldbc.32.ip q5, x31, 0          \n\t"
        "esp.zero.q      q4                  \n\t"
        TILE_RQ_VEC2(q0, q1)
        TILE_RQ_VEC2(q2, q3)
        /* Low byte of each 32-bit lane, lanes in order. */
        "esp.vunzip.16   q0, q1              \n\t"
        "esp.vunzip.16   q2, q3              \n\t"
        "esp.vunzip.8    q0, q2              \n\t"
        "mv     x31, %[row]                  \n\t"
        "esp.vst.128.ip  q0, x31, 0          \n\t"
        :
        : [res] "r"(res), [e1] "r"(e1), [rnd] "r"(rnd),
          [lo] "r"(act_min), [hi] "r"(act_max), [row] "r"(row)
        : "x28", "x29", "x30", "x31", "memory"
    );
}

/*
 * Requantize the 16 QACC lanes (16 pixels of one output channel) into one
 * 16-byte tile row. Same formula as esp_nn_conv_requant_lanes_fast, with
 * prm = {2 * comb, 2 * mult, rnd} and e1 = 1 - shift.
 *
 * PIE has no 32-bit multiply, so only `lw, addx2, mulhsu, sw` stay scalar.
 * The sign fix, rounding, shift, clamp and the pack to bytes run on four
 * lanes per PIE instruction. The core issues one instruction per cycle:
 * about 100 instructions per row against about 170 for the scalar requant
 * with strided byte stores.
 *
 * `res` is a 16-byte aligned 64-byte buffer. `row` is 16-byte aligned.
 */
static inline __attribute__((always_inline))
void esp_nn_conv_requant_tile_row(int32_t *res, const int32_t *prm,
                                  int32_t e1, int32_t act_min,
                                  int32_t act_max, int8_t *row)
{
    ESP_NN_QACC_EXTRACT_S32(res);
    TILE_RQ_SCALAR(res, res, prm[0], prm[1], 4);
    esp_nn_conv_requant_tile_vec(res, prm + 2, e1, act_min, act_max, row);
}

/* Requant gate of esp_nn_conv_vrq_tile8 for one channel: mult splits
 * into int16 halves, the right shift rs = -shift is in [1, 20],
 * (1 + 2 * out_offset) << (rs - min(rs, 14)) fits int16, and
 * |acc + comb| < 2^26 for |acc| <= count * 128 * 128. */
static inline bool esp_nn_conv_vrq_ok(int32_t comb, int32_t mult,
                                      int32_t shift, int32_t count,
                                      int32_t out_offset)
{
    const int32_t rs = -shift;
    if (mult < 0 || mult >= 0x7fff8000 || rs < 1 || rs > 20 ||
            out_offset < -128 || out_offset > 127) {
        return false;
    }
    const int32_t ra = (1 + 2 * out_offset) * (1 << (rs - (rs < 14 ? rs : 14)));
    const int64_t bound = (int64_t) count * 128 * 128 +
                          (comb < 0 ? -(int64_t) comb : comb);
    return ra >= -32768 && ra <= 32767 && bound < (1LL << 26);
}

/* Per-channel constants of esp_nn_conv_vrq_tile8, 12 bytes:
 * p[0] = comb, then int16 ml, mh (mult = mh * 2^16 + ml, ml signed) and
 * int16 ra, rb (ra * rb = (1 + 2 * out_offset) << rs). */
static inline void esp_nn_conv_vrq_params(int32_t comb, int32_t mult,
                                          int32_t shift, int32_t out_offset,
                                          int32_t *p)
{
    const int32_t rs = -shift;
    const int32_t ml = (int16_t) mult;
    const int32_t mh = (mult - ml) >> 16;
    const int32_t b = rs < 14 ? rs : 14;
    const int32_t ra = (1 + 2 * out_offset) * (1 << (rs - b));
    const int32_t rb = 1 << b;
    int16_t *h = (int16_t *) (p + 1);
    p[0] = comb;
    h[0] = (int16_t) ml;
    h[1] = (int16_t) mh;
    h[2] = (int16_t) ra;
    h[3] = (int16_t) rb;
}

/*
 * The 16-bit constant loads of CONV_VRQ_HALF. Under ESP_NN_VLDBC_IP_BROKEN
 * they step with esp.vldbc.16.xp through x12 = 2 and x13 = -10, which
 * CONV_VRQ_STEPS sets.
 */
#if ESP_NN_VLDBC_IP_BROKEN
#define CONV_VRQ_LD16(q)      "esp.vldbc.16.xp " q ", x31, x12        \n\t"
#define CONV_VRQ_LD16_BACK(q) "esp.vldbc.16.xp " q ", x31, x13        \n\t"
#define CONV_VRQ_STEPS        "li     x12, 2                       \n\t" \
                              "li     x13, -10                     \n\t"
#define CONV_VRQ_CLOBBERS     "x12", "x13",
#else
#define CONV_VRQ_LD16(q)      "esp.vldbc.16.ip " q ", x31, 2          \n\t"
#define CONV_VRQ_LD16_BACK(q) "esp.vldbc.16.ip " q ", x31, -10        \n\t"
#define CONV_VRQ_STEPS        ""
#define CONV_VRQ_CLOBBERS
#endif

/*
 * One half (8 lanes) of a tile row of esp_nn_conv_vrq_tile8. x30 = the
 * s32 lanes, x31 = the channel constants, x26 = the 8 output bytes.
 * q6 = int16 ones, q7 = 0, x28 = 14, x29 = 16, x27 = rs + 1, x24/x25 =
 * the activation range.
 * The math is that of esp_nn_dw_vrq_riscv_pie with per-channel scalars
 * broadcast: v = acc + comb = vh * 2^16 + vl (vl signed),
 * H = 4 vh mh + floor((vh ml + vl mh + floor(vl ml / 2^16)) / 2^14),
 * out = (H + 1 - 2 (v < 0) + ra rb) >> (rs + 1), saturated to int16 and
 * clamped. Every product is a 16 x 16 bit one in the QACC.
 */
#define CONV_VRQ_HALF \
        "esp.vld.128.ip  q0, x30, 16         \n\t" \
        "esp.vldbc.32.ip q4, x31, 4          \n\t" \
        "esp.vld.128.ip  q1, x30, 16         \n\t" \
        "esp.vadd.s32    q0, q0, q4          \n\t" \
        "esp.vadd.s32    q1, q1, q4          \n\t" \
        CONV_VRQ_LD16("q4")                        \
        "esp.vunzip.16   q0, q1              \n\t" \
        CONV_VRQ_LD16("q5")                        \
        "esp.vcmp.lt.s16 q2, q0, q7          \n\t" \
        "esp.zero.qacc                       \n\t" \
        "esp.vsub.s16    q3, q1, q2          \n\t" \
        "esp.vmulas.s16.qacc q0, q4          \n\t" \
        "esp.vcmp.lt.s16 q2, q1, q7          \n\t" \
        "esp.srcmb.s16.qacc q1, x29, 1       \n\t" \
        "esp.vmulas.s16.qacc q3, q4          \n\t" \
        "esp.vmulas.s16.qacc q0, q5          \n\t" \
        CONV_VRQ_LD16("q4")                        \
        "esp.vadd.s16    q3, q3, q3          \n\t" \
        "esp.orq         q2, q2, q6          \n\t" \
        "esp.vadd.s16    q3, q3, q3          \n\t" \
        "esp.srcmb.s16.qacc q1, x28, 1       \n\t" \
        "esp.vmulas.s16.qacc q3, q5          \n\t" \
        CONV_VRQ_LD16_BACK("q0")                   \
        "esp.vmulas.s16.qacc q2, q6          \n\t" \
        "esp.vmulas.s16.qacc q4, q0          \n\t" \
        "esp.srcmb.s16.qacc q1, x27, 1       \n\t" \
        "esp.vsat.s16    q1, q1, x24, x25    \n\t" \
        "esp.vunzip.8    q1, q0              \n\t" \
        "esp.vst.l.64.ip q1, x26, 8          \n\t"

/* Loop body of esp_nn_conv_vrq_tile8: the two halves one after the other. */
#define CONV_VRQ_BODY_SEQ \
        CONV_VRQ_HALF \
        CONV_VRQ_HALF \
        "addi   x31, x31, 12                 \n\t" \
        "addi   %[n], %[n], -1               \n\t"

/* Loop body of esp_nn_conv_vrq_tile8: two CONV_VRQ_HALF passes, the second
 * with q0/q1 and q2/q3 swapped, so the first pass's srcmb, vsat, vunzip and
 * store chain overlaps the second pass's loads, and the second pass's chain
 * overlaps the loop counters. */
#define CONV_VRQ_BODY_PAIR \
        "esp.vld.128.ip  q0, x30, 16          \n\t" \
        "esp.vldbc.32.ip q4, x31, 4           \n\t" \
        "esp.vld.128.ip  q1, x30, 16          \n\t" \
        "esp.vadd.s32    q0, q0, q4           \n\t" \
        "esp.vadd.s32    q1, q1, q4           \n\t" \
        CONV_VRQ_LD16("q4")                         \
        "esp.vunzip.16   q0, q1               \n\t" \
        CONV_VRQ_LD16("q5")                         \
        "esp.vcmp.lt.s16 q2, q0, q7           \n\t" \
        "esp.zero.qacc                        \n\t" \
        "esp.vsub.s16    q3, q1, q2           \n\t" \
        "esp.vmulas.s16.qacc q0, q4           \n\t" \
        "esp.vcmp.lt.s16 q2, q1, q7           \n\t" \
        "esp.srcmb.s16.qacc q1, x29, 1        \n\t" \
        "esp.vmulas.s16.qacc q3, q4           \n\t" \
        "esp.vmulas.s16.qacc q0, q5           \n\t" \
        CONV_VRQ_LD16("q4")                         \
        "esp.vadd.s16    q3, q3, q3           \n\t" \
        "esp.orq         q2, q2, q6           \n\t" \
        "esp.vadd.s16    q3, q3, q3           \n\t" \
        "esp.srcmb.s16.qacc q1, x28, 1        \n\t" \
        "esp.vmulas.s16.qacc q3, q5           \n\t" \
        CONV_VRQ_LD16_BACK("q0")                    \
        "esp.vmulas.s16.qacc q2, q6           \n\t" \
        "esp.vmulas.s16.qacc q4, q0           \n\t" \
        "esp.srcmb.s16.qacc q1, x27, 1        \n\t" \
        "esp.vld.128.ip  q2, x30, 16          \n\t" \
        "esp.vsat.s16    q1, q1, x24, x25     \n\t" \
        "esp.vldbc.32.ip q4, x31, 4           \n\t" \
        "esp.vunzip.8    q1, q0               \n\t" \
        "esp.vld.128.ip  q3, x30, 16          \n\t" \
        "esp.vst.l.64.ip q1, x26, 8           \n\t" \
        "esp.vadd.s32    q2, q2, q4           \n\t" \
        "esp.vadd.s32    q3, q3, q4           \n\t" \
        CONV_VRQ_LD16("q4")                         \
        "esp.vunzip.16   q2, q3               \n\t" \
        CONV_VRQ_LD16("q5")                         \
        "esp.vcmp.lt.s16 q0, q2, q7           \n\t" \
        "esp.zero.qacc                        \n\t" \
        "esp.vsub.s16    q1, q3, q0           \n\t" \
        "esp.vmulas.s16.qacc q2, q4           \n\t" \
        "esp.vcmp.lt.s16 q0, q3, q7           \n\t" \
        "esp.srcmb.s16.qacc q3, x29, 1        \n\t" \
        "esp.vmulas.s16.qacc q1, q4           \n\t" \
        "esp.vmulas.s16.qacc q2, q5           \n\t" \
        CONV_VRQ_LD16("q4")                         \
        "esp.vadd.s16    q1, q1, q1           \n\t" \
        "esp.orq         q0, q0, q6           \n\t" \
        "esp.vadd.s16    q1, q1, q1           \n\t" \
        "esp.srcmb.s16.qacc q3, x28, 1        \n\t" \
        "esp.vmulas.s16.qacc q1, q5           \n\t" \
        CONV_VRQ_LD16_BACK("q2")                    \
        "esp.vmulas.s16.qacc q0, q6           \n\t" \
        "esp.vmulas.s16.qacc q4, q2           \n\t" \
        "esp.srcmb.s16.qacc q3, x27, 1        \n\t" \
        "addi   x31, x31, 12                  \n\t" \
        "esp.vsat.s16    q3, q3, x24, x25     \n\t" \
        "addi   %[n], %[n], -1               \n\t" \
        "esp.vunzip.8    q3, q2               \n\t" \
        "esp.vst.l.64.ip q3, x26, 8           \n\t"

#define CONV_VRQ_TILE8_ASM(BODY) \
    asm volatile ( \
        "mv     x30, %[res]                  \n\t" \
        "mv     x31, %[prm]                  \n\t" \
        "mv     x26, %[tile]                 \n\t" \
        "mv     x24, %[lo]                   \n\t" \
        "mv     x25, %[hi]                   \n\t" \
        "li     x28, 14                      \n\t" \
        "li     x29, 16                      \n\t" \
        CONV_VRQ_STEPS                             \
        /* q7 = 0, q6 = int16 ones */ \
        "esp.zero.q      q7                  \n\t" \
        "esp.vcmp.eq.s16 q6, q7, q7          \n\t" \
        "esp.vsub.s16    q6, q7, q6          \n\t" \
        "1:                                  \n\t" \
        /* x27 = rs + 1 = 1 - shift */ \
        "lw     x27, 0(%[sp])                \n\t" \
        "addi   %[sp], %[sp], 4              \n\t" \
        "neg    x27, x27                     \n\t" \
        "addi   x27, x27, 1                  \n\t" \
        BODY \
        "bnez   %[n], 1b                     \n\t" \
        : [sp] "+r"(sp), [n] "+r"(n) \
        : [res] "r"(res), [prm] "r"(prm), [tile] "r"(tile), \
          [lo] "r"(act_min), [hi] "r"(act_max) \
        : CONV_VRQ_CLOBBERS "x24", "x25", "x26", "x27", \
          "x28", "x29", "x30", "x31", "memory" \
    );

/*
 * Requantizes the 8 channels of a tile at once, on PIE only: the int32
 * multiply runs as 16 x 16 bit products (see CONV_VRQ_HALF). Bit-exact with
 * the TFLM requant under esp_nn_conv_vrq_ok. res holds their 16 lanes
 * each (8 x 64 bytes, already extracted from the QACC), prm their
 * constants (12 bytes each), shift their shifts. The fixed registers
 * and the q6/q7 constants are set once for the 8 rows. `tile` gets 8 rows
 * of 16 bytes. Clobbers q0-q7 and the QACC. `pair` picks
 * CONV_VRQ_BODY_PAIR over CONV_VRQ_BODY_SEQ.
 */
static inline __attribute__((always_inline))
void esp_nn_conv_vrq_tile8(const int32_t *res, const int32_t *prm,
                           const int32_t *shift, int32_t act_min,
                           int32_t act_max, int8_t *tile,
                           bool pair)
{
    const int32_t *sp = shift;
    int32_t n = 8;
    if (pair) {
        CONV_VRQ_TILE8_ASM(CONV_VRQ_BODY_PAIR);
    } else {
        CONV_VRQ_TILE8_ASM(CONV_VRQ_BODY_SEQ);
    }
}

/*
 * Transposes an 8 x 16 byte tile (row j = output channel j, byte p =
 * pixel p) and stores pixel p's 8 bytes at out + p * stride.
 */
static inline __attribute__((always_inline))
void esp_nn_conv_tile8x16_store(const int8_t *tile, int8_t *out,
                                int32_t stride)
{
    asm volatile (
        "mv     x30, %[t]                    \n\t"
        "esp.vld.128.ip  q0, x30, 16         \n\t"
        "esp.vld.128.ip  q1, x30, 16         \n\t"
        "esp.vld.128.ip  q2, x30, 16         \n\t"
        "esp.vld.128.ip  q3, x30, 16         \n\t"
        "esp.vld.128.ip  q4, x30, 16         \n\t"
        "esp.vld.128.ip  q5, x30, 16         \n\t"
        "esp.vld.128.ip  q6, x30, 16         \n\t"
        "esp.vld.128.ip  q7, x30, 16         \n\t"
        "mv     x31, %[o]                    \n\t"
        "mv     x29, %[s]                    \n\t"
        ESP_NN_PIE_ZIP8X16
        /* Pixels 0-1, 2-3, ... 14-15 are in q0 q4 q2 q6 q1 q5 q3 q7. */
        "esp.vst.l.64.xp q0, x31, x29        \n\t"
        "esp.vst.h.64.xp q0, x31, x29        \n\t"
        "esp.vst.l.64.xp q4, x31, x29        \n\t"
        "esp.vst.h.64.xp q4, x31, x29        \n\t"
        "esp.vst.l.64.xp q2, x31, x29        \n\t"
        "esp.vst.h.64.xp q2, x31, x29        \n\t"
        "esp.vst.l.64.xp q6, x31, x29        \n\t"
        "esp.vst.h.64.xp q6, x31, x29        \n\t"
        "esp.vst.l.64.xp q1, x31, x29        \n\t"
        "esp.vst.h.64.xp q1, x31, x29        \n\t"
        "esp.vst.l.64.xp q5, x31, x29        \n\t"
        "esp.vst.h.64.xp q5, x31, x29        \n\t"
        "esp.vst.l.64.xp q3, x31, x29        \n\t"
        "esp.vst.h.64.xp q3, x31, x29        \n\t"
        "esp.vst.l.64.xp q7, x31, x29        \n\t"
        "esp.vst.h.64.xp q7, x31, x29        \n\t"
        :
        : [t] "r"(tile), [o] "r"(out), [s] "r"(stride)
        : "x29", "x30", "x31", "memory"
    );
}
