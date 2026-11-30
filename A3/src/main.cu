/**
 * Benchmark driver for the A3 GEMM kernels.
 *
 * Generates a random 0/1 adjacency matrix A (as in A2), computes C = A * A
 * with each kernel in GEMM.hpp, checks the result against a reference, and
 * reports average time, achieved TFLOP/s and percent of peak.
 *
 * Usage: a3 [n=4096] [reps=20] [peak_tflops]
 *   peak_tflops overrides the built-in peak for the detected GPU (see
 *   lookup_peak_tflops). Check it against the rubric's definition of peak.
 */

#include <cmath>     // std::fabs
#include <cstdio>    // printf (used by cuda_common.h macros)
#include <cstdlib>   // std::atoi, std::atof
#include <iomanip>   // std::setw, std::setprecision
#include <iostream>
#include <string>
#include <vector>

#include <cuda_fp16.h>

#include "cuda_common.h"
#include "data_generator.h"
#include "GEMM.hpp"

namespace {

/**
 * Peak dense tensor-core throughput in TFLOP/s for FP16 inputs with FP32
 * accumulation, by device name. Returns 0 if unknown.
 * TODO: confirm these against the rubric / NVIDIA spec sheet for the GPU we
 * are graded on, and add entries for other precisions if we switch to them.
 */
double lookup_peak_tflops( std::string const& device_name )
{
    if( device_name.find( "T4" ) != std::string::npos ) return 65.0; // Tesla T4 spec sheet, FP16 mixed precision
    return 0.0;
}

/** Slow but obviously-correct CPU GEMM, used to validate the GPU reference for small n. */
std::vector< int > cpu_gemm( std::vector< int > const& a, std::vector< int > const& b, std::size_t n )
{
    std::vector< int > c( n * n, 0 );
    for( std::size_t i = 0; i < n; ++i )
        for( std::size_t k = 0; k < n; ++k )
        {
            int const a_ik = a[ i * n + k ];
            if( a_ik == 0 ) continue;
            for( std::size_t j = 0; j < n; ++j ) c[ i * n + j ] += a_ik * b[ k * n + j ];
        }
    return c;
}

/** Counts cells where got differs from expected (values compared after rounding). */
template < typename T >
std::size_t count_mismatches( std::vector< T > const& got, std::vector< int > const& expected )
{
    std::size_t bad = 0;
    for( std::size_t i = 0; i < got.size(); ++i )
    {
        bad += std::fabs( static_cast< double >( got[ i ] ) - expected[ i ] ) > 0.5;
    }
    return bad;
}

/** Runs `launch` once to warm up, then `reps` times, and returns the mean time in ms. */
template < typename Launch >
float time_kernel( Launch launch, int reps )
{
    launch();
    CHECK_ERROR( "warm-up launch" );
    CUDA_CALL( cudaDeviceSynchronize() );

    cudaEvent_t start, stop;
    CUDA_CALL( cudaEventCreate( &start ) );
    CUDA_CALL( cudaEventCreate( &stop ) );

    CUDA_CALL( cudaEventRecord( start ) );
    for( int r = 0; r < reps; ++r ) launch();
    CUDA_CALL( cudaEventRecord( stop ) );
    CUDA_CALL( cudaEventSynchronize( stop ) );
    CHECK_ERROR( "timed launches" );

    float total_ms = 0.f;
    CUDA_CALL( cudaEventElapsedTime( &total_ms, start, stop ) );
    CUDA_CALL( cudaEventDestroy( start ) );
    CUDA_CALL( cudaEventDestroy( stop ) );
    return total_ms / reps;
}

/** Times one kernel, copies back its output, verifies it, and prints a result row. */
template < typename TOut, typename Launch >
void benchmark( std::string const& name, Launch launch, TOut const * d_c, std::size_t n, int reps,
                std::vector< int > const& expected, double peak_tflops )
{
    float const ms = time_kernel( launch, reps );

    std::vector< TOut > host_c( n * n );
    CUDA_CALL( cudaMemcpy( host_c.data(), d_c, sizeof( TOut ) * n * n, cudaMemcpyDeviceToHost ) );
    std::size_t const wrong = count_mismatches( host_c, expected );

    double const flops  = 2.0 * n * n * n;
    double const tflops = flops / ( ms * 1e-3 ) / 1e12;

    std::cout << std::left  << std::setw( 14 ) << name
              << std::right << std::fixed << std::setprecision( 3 )
              << std::setw( 12 ) << ms << " ms"
              << std::setw( 10 ) << tflops << " TFLOP/s";
    if( peak_tflops > 0 ) std::cout << std::setw( 8 ) << std::setprecision( 1 ) << 100.0 * tflops / peak_tflops << "% peak";
    std::cout << "   " << ( wrong == 0 ? "OK" : "FAILED (" + std::to_string( wrong ) + " wrong cells)" ) << std::endl;
}

} // namespace

int main( int argc, char ** argv )
{
    using namespace csc485b;

    std::size_t const n    = argc > 1 ? std::atoi( argv[ 1 ] ) : 4096;
    int         const reps = argc > 2 ? std::atoi( argv[ 2 ] ) : 20;

    cudaDeviceProp prop;
    CUDA_CALL( cudaGetDeviceProperties( &prop, 0 ) );
    double const peak_tflops = argc > 3 ? std::atof( argv[ 3 ] ) : lookup_peak_tflops( prop.name );

    std::cout << "Device: " << prop.name << " (sm_" << prop.major << prop.minor << ")\n"
              << "n = " << n << ", reps = " << reps << ", peak = ";
    if( peak_tflops > 0 ) std::cout << peak_tflops << " TFLOP/s\n";
    else                  std::cout << "unknown (pass as 3rd arg)\n";
    std::cout << std::endl;

    // Create input: A2-style dense graph, ~50% edge density.
    std::vector< int >  const host_a      = a3::generate_adjacency_matrix( n, 50 );
    std::vector< half > const host_a_half = a3::convert_matrix< half >( host_a );

    int * d_a_int;  int * d_c_int;
    half * d_a_half; float * d_c_float;
    CUDA_CALL( cudaMalloc( (void**)&d_a_int,   sizeof( int )   * n * n ) );
    CUDA_CALL( cudaMalloc( (void**)&d_c_int,   sizeof( int )   * n * n ) );
    CUDA_CALL( cudaMalloc( (void**)&d_a_half,  sizeof( half )  * n * n ) );
    CUDA_CALL( cudaMalloc( (void**)&d_c_float, sizeof( float ) * n * n ) );
    CUDA_CALL( cudaMemcpy( d_a_int,  host_a.data(),      sizeof( int )  * n * n, cudaMemcpyHostToDevice ) );
    CUDA_CALL( cudaMemcpy( d_a_half, host_a_half.data(), sizeof( half ) * n * n, cudaMemcpyHostToDevice ) );

    // Reference result from the A2 tiled kernel (validated on the CPU when n is small).
    a3::gpu::run_gemm_tiled( d_a_int, d_a_int, d_c_int, n );
    CHECK_ERROR( "reference gemm" );
    std::vector< int > expected( n * n );
    CUDA_CALL( cudaMemcpy( expected.data(), d_c_int, sizeof( int ) * n * n, cudaMemcpyDeviceToHost ) );
    if( n <= 1024 )
    {
        std::size_t const wrong = count_mismatches( expected, cpu_gemm( host_a, host_a, n ) );
        std::cout << "Reference vs CPU: " << ( wrong == 0 ? "OK" : "MISMATCH" ) << "\n" << std::endl;
    }

    // Benchmarks. Clear outputs first so a stale result can't pass verification.
    CUDA_CALL( cudaMemset( d_c_int, 0, sizeof( int ) * n * n ) );
    benchmark( "naive (int)", [&]{ a3::gpu::run_gemm_naive( d_a_int, d_a_int, d_c_int, n ); },
               d_c_int, n, reps, expected, peak_tflops );

    CUDA_CALL( cudaMemset( d_c_int, 0, sizeof( int ) * n * n ) );
    benchmark( "tiled (int)", [&]{ a3::gpu::run_gemm_tiled( d_a_int, d_a_int, d_c_int, n ); },
               d_c_int, n, reps, expected, peak_tflops );

    CUDA_CALL( cudaMemset( d_c_float, 0, sizeof( float ) * n * n ) );
    benchmark( "tensor (half)", [&]{ a3::gpu::run_gemm_tensor_core( d_a_half, d_a_half, d_c_float, n ); },
               d_c_float, n, reps, expected, peak_tflops );

    cudaFree( d_c_float );
    cudaFree( d_a_half );
    cudaFree( d_c_int );
    cudaFree( d_a_int );

    return EXIT_SUCCESS;
}
