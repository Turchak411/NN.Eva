using System;
using System.Diagnostics;

namespace NN.Eva
{
    /// <summary>
    /// Products of row-major matrices in spans for the layers: A·B, A·Bᵀ and Aᵀ·B, with or without accumulation into C.
    /// The implementation is simple and correct; the fast one (docs/GENERATIVE_PLAN.md, 8.3) replaces it without
    /// changing the signatures or the layers
    /// </summary>
    /// <remarks>
    /// Each element of C is a dot product summed in float in a fixed order, then written to C or, with accumulation,
    /// added to it once: the result is deterministic, and all three products round the same way. Float and not double,
    /// as in BLAS: the fast implementation multiplies vectors of float (an exception from decision 1 of 0.4).
    /// C must not overlap A or B
    /// </remarks>
    internal static class MatrixMath
    {
        /// <summary>
        /// C[m, n] = A[m, k] · B[k, n], or C += A · B with <paramref name="accumulate"/>
        /// </summary>
        public static void Multiply(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int m, int k, int n, bool accumulate)
        {
            CheckSizes(a, m * k, b, k * n, c, m * n);
            for (int i = 0; i < m; i++)
            {
                ReadOnlySpan<float> aRow = a.Slice(i * k, k);
                for (int j = 0; j < n; j++)
                {
                    float sum = 0;
                    for (int p = 0; p < k; p++)
                    {
                        sum += aRow[p] * b[p * n + j];
                    }

                    Store(c, i * n + j, sum, accumulate);
                }
            }
        }

        /// <summary>
        /// C[m, n] = A[m, k] · B[n, k]ᵀ, or C += A · Bᵀ with <paramref name="accumulate"/>: dot products of the rows
        /// </summary>
        public static void MultiplyTransposedB(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int m, int k, int n, bool accumulate)
        {
            CheckSizes(a, m * k, b, n * k, c, m * n);
            for (int i = 0; i < m; i++)
            {
                ReadOnlySpan<float> aRow = a.Slice(i * k, k);
                for (int j = 0; j < n; j++)
                {
                    ReadOnlySpan<float> bRow = b.Slice(j * k, k);
                    float sum = 0;
                    for (int p = 0; p < k; p++)
                    {
                        sum += aRow[p] * bRow[p];
                    }

                    Store(c, i * n + j, sum, accumulate);
                }
            }
        }

        /// <summary>
        /// C[m, n] = A[k, m]ᵀ · B[k, n], or C += Aᵀ · B with <paramref name="accumulate"/>
        /// </summary>
        public static void MultiplyTransposedA(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int m, int k, int n, bool accumulate)
        {
            CheckSizes(a, k * m, b, k * n, c, m * n);
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    float sum = 0;
                    for (int p = 0; p < k; p++)
                    {
                        sum += a[p * m + i] * b[p * n + j];
                    }

                    Store(c, i * n + j, sum, accumulate);
                }
            }
        }

        private static void Store(Span<float> c, int index, float sum, bool accumulate)
        {
            c[index] = accumulate ? c[index] + sum : sum;
        }

        [Conditional("DEBUG")]
        private static void CheckSizes(ReadOnlySpan<float> a, int aSize, ReadOnlySpan<float> b, int bSize, Span<float> c, int cSize)
        {
            Debug.Assert(a.Length >= aSize && b.Length >= bSize && c.Length >= cSize, "A matrix is smaller than its dimensions.");
            Debug.Assert(!c.Overlaps(a) && !c.Overlaps(b), "C overlaps A or B.");
        }
    }
}
