/**
 * General (dense) matrix-matrix multiplication kernels, C = A * B.
 *
 * Extracted from the A2 DenseGraph two-hop reachability code. Matrices are
 * square n x n and stored row-major, exactly like the A2 adjacency matrix.
 * The A2-specific post-processing (zero the diagonal, clamp to {0,1}) is not
 * part of GEMM and lives outside this file.
 *
 * Kernels:
 *   - gemm_naive        : one thread per output cell (A2 two_hop_reachability)
 *   - gemm_tiled        : shared-memory tiling        (A2 two_hop_tiled)
 *   - gemm_tensor_core  : TODO - tensor cores + lower precision (the A3 work)
 */
#pragma once

#include <cstddef>       // std::size_t
#include <cuda_fp16.h>   // half
#include <mma.h>         // nvcuda::wmma (tensor core fragments)

#include "cuda_common.h"

namespace csc485b {
namespace a3      {
namespace gpu     {

/* ---------------------------------------------------------------------- */
/* Baseline 1: naive, one thread per output cell                          */
/* ---------------------------------------------------------------------- */

template < typename TIn, typename TAcc >
__global__
void gemm_naive( TIn const * a, TIn const * b, TAcc * c, std::size_t n )
{
    std::size_t const row = blockIdx.y * blockDim.y + threadIdx.y;
    std::size_t const col = blockIdx.x * blockDim.x + threadIdx.x;
    if( row >= n || col >= n ) return;

    TAcc result = 0;
    for( std::size_t k = 0; k < n; ++k )
    {
        result += static_cast< TAcc >( a[ row * n + k ] ) * static_cast< TAcc >( b[ k * n + col ] );
    }
    c[ row * n + col ] = result;
}

template < typename TIn, typename TAcc >
inline void run_gemm_naive( TIn const * d_a, TIn const * d_b, TAcc * d_c, std::size_t n )
{
    dim3 const threads( 16, 16 );
    dim3 const blocks( static_cast< unsigned >( ( n + threads.x - 1 ) / threads.x ),
                       static_cast< unsigned >( ( n + threads.y - 1 ) / threads.y ) );
    gemm_naive< TIn, TAcc ><<< blocks, threads >>>( d_a, d_b, d_c, n );
}

/* ---------------------------------------------------------------------- */
/* Baseline 2: shared-memory tiled (from A2 two_hop_tiled)                */
/* ---------------------------------------------------------------------- */

template < typename TIn, typename TAcc, std::size_t TILE >
__global__
void gemm_tiled( TIn const * a, TIn const * b, TAcc * c, std::size_t n )
{
    __shared__ TIn tile_a[ TILE ][ TILE ];
    __shared__ TIn tile_b[ TILE ][ TILE ];

    std::size_t const tr  = threadIdx.y;
    std::size_t const tc  = threadIdx.x;
    std::size_t const row = blockIdx.y * TILE + tr;
    std::size_t const col = blockIdx.x * TILE + tc;

    TAcc result = 0;
    std::size_t const num_tiles = ( n + TILE - 1 ) / TILE;

    for( std::size_t t = 0; t < num_tiles; ++t )
    {
        std::size_t const a_col = t * TILE + tc;
        std::size_t const b_row = t * TILE + tr;

        // Pad out-of-range cells with zero so any n works, not just multiples of TILE.
        tile_a[ tr ][ tc ] = ( row < n && a_col < n ) ? a[ row * n + a_col ] : TIn( 0 );
        tile_b[ tr ][ tc ] = ( b_row < n && col < n ) ? b[ b_row * n + col ] : TIn( 0 );
        __syncthreads();

        for( std::size_t k = 0; k < TILE; ++k )
        {
            result += static_cast< TAcc >( tile_a[ tr ][ k ] ) * static_cast< TAcc >( tile_b[ k ][ tc ] );
        }
        __syncthreads();
    }

    if( row < n && col < n )
    {
        c[ row * n + col ] = result;
    }
}

template < typename TIn, typename TAcc, std::size_t TILE = 32 >
inline void run_gemm_tiled( TIn const * d_a, TIn const * d_b, TAcc * d_c, std::size_t n )
{
    dim3 const threads( TILE, TILE );
    unsigned const tiles_per_dim = static_cast< unsigned >( ( n + TILE - 1 ) / TILE );
    dim3 const blocks( tiles_per_dim, tiles_per_dim );
    gemm_tiled< TIn, TAcc, TILE ><<< blocks, threads >>>( d_a, d_b, d_c, n );
}

/* ---------------------------------------------------------------------- */
/* A3: tensor cores + lower precision                                     */
/* ---------------------------------------------------------------------- */

// WMMA fragment shape. 16x16x16 is the common half-precision shape on sm_75+.
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

/**
 * TODO(A3): implement C = A * B on tensor cores.
 *
 * Starting point: half inputs, float accumulator (0/1 adjacency entries are
 * exact in half; float accumulation is exact for counts up to 2^24).
 * Ideas to work through:
 *   1. One warp per 16x16 output tile using nvcuda::wmma load/mma/store.
 *   2. Stage A/B tiles through shared memory so each warp reuses them.
 *   3. Each warp computes several output tiles (register blocking).
 *   4. Double-buffer shared memory loads (cp.async on sm_80+).
 *   5. Try even lower precision (int8 -> int32, or b1 with popc) for 0/1 data.
 *
 * Until this is written the benchmark will report it as FAILED.
 */
__global__
void gemm_tensor_core( half const * a, half const * b, float * c, std::size_t n )
{
    using namespace nvcuda;
    // IMPLEMENT ME!
    (void)a; (void)b; (void)c; (void)n;
}

inline void run_gemm_tensor_core( half const * d_a, half const * d_b, float * d_c, std::size_t n )
{
    // TODO(A3): pick a launch configuration that matches the kernel above.
    // Placeholder: one warp per 16x16 output tile.
    unsigned const tiles_per_dim = static_cast< unsigned >( ( n + WMMA_M - 1 ) / WMMA_M );
    dim3 const threads( 32 );
    dim3 const blocks( tiles_per_dim, tiles_per_dim );
    gemm_tensor_core<<< blocks, threads >>>( d_a, d_b, d_c, n );
}

} // namespace gpu
} // namespace a3
} // namespace csc485b
