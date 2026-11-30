/**
 * Functions for generating random input matrices with a fixed seed.
 */
#pragma once

#include <cstddef>  // std::size_t
#include <random>   // std::mt19937, std::uniform_int_distribution
#include <vector>

namespace csc485b {
namespace a3      {

/**
 * Generates a symmetric n x n 0/1 adjacency matrix (row-major) with a zero
 * diagonal, where each edge exists with roughly `percent_density` percent
 * probability. Same style of Erdős-Rényi graph as A2.
 */
inline std::vector< int > generate_adjacency_matrix( std::size_t n, int percent_density, std::size_t seed = 20241008 )
{
    std::mt19937 rng( static_cast< unsigned >( seed ) );
    std::uniform_int_distribution<> distrib( 0, 100 );

    std::vector< int > matrix( n * n, 0 );
    for( std::size_t u = 0; u < n; ++u )
    {
        for( std::size_t v = u + 1; v < n; ++v )
        {
            if( distrib( rng ) <= percent_density )
            {
                matrix[ u * n + v ] = 1;
                matrix[ v * n + u ] = 1;
            }
        }
    }
    return matrix;
}

/** Converts a matrix element-wise to another type (e.g., int -> half). */
template < typename TOut, typename TIn >
std::vector< TOut > convert_matrix( std::vector< TIn > const& in )
{
    std::vector< TOut > out( in.size() );
    for( std::size_t i = 0; i < in.size(); ++i )
    {
        out[ i ] = static_cast< TOut >( static_cast< float >( in[ i ] ) );
    }
    return out;
}

} // namespace a3
} // namespace csc485b
