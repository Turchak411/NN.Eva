using System;
using System.Diagnostics;

namespace NN.Eva
{
    /// <summary>
    /// Products of row-major matrices in spans for the layers: A·B, A·Bᵀ and Aᵀ·B, with or without accumulation into C.
    /// The implementation is simple and correct; the fast one (docs/GENERATIVE_PLAN.md, 8.3) replaces it without
    /// changing the signatures or the layers. The sums are in float, in a fixed order: the result is deterministic
    /// </summary>
    internal static class MatrixMath
    {
        /// <summary>
        /// C[m, n] = A[m, k] · B[k, n], or C += A · B with <paramref name="accumulate"/>
        /// </summary>
        public static void Multiply(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int m, int k, int n, bool accumulate)
        {
            CheckSizes(a.Length, m * k, b.Length, k * n, c.Length, m * n);
            if (!accumulate)
            {
                c.Slice(0, m * n).Clear();
            }

            // i-p-j: the rows of B and C are read in order
            for (int i = 0; i < m; i++)
            {
                Span<float> cRow = c.Slice(i * n, n);
                for (int p = 0; p < k; p++)
                {
                    float aip = a[i * k + p];
                    ReadOnlySpan<float> bRow = b.Slice(p * n, n);
                    for (int j = 0; j < n; j++)
                    {
                        cRow[j] += aip * bRow[j];
                    }
                }
            }
        }

        /// <summary>
        /// C[m, n] = A[m, k] · B[n, k]ᵀ, or C += A · Bᵀ with <paramref name="accumulate"/>: dot products of the rows
        /// </summary>
        public static void MultiplyTransposedB(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int m, int k, int n, bool accumulate)
        {
            CheckSizes(a.Length, m * k, b.Length, n * k, c.Length, m * n);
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

                    c[i * n + j] = accumulate ? c[i * n + j] + sum : sum;
                }
            }
        }

        /// <summary>
        /// C[m, n] = A[k, m]ᵀ · B[k, n], or C += Aᵀ · B with <paramref name="accumulate"/>
        /// </summary>
        public static void MultiplyTransposedA(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int m, int k, int n, bool accumulate)
        {
            CheckSizes(a.Length, k * m, b.Length, k * n, c.Length, m * n);
            if (!accumulate)
            {
                c.Slice(0, m * n).Clear();
            }

            // p-i-j: the rows of A, B and C are read in order
            for (int p = 0; p < k; p++)
            {
                ReadOnlySpan<float> bRow = b.Slice(p * n, n);
                for (int i = 0; i < m; i++)
                {
                    float api = a[p * m + i];
                    Span<float> cRow = c.Slice(i * n, n);
                    for (int j = 0; j < n; j++)
                    {
                        cRow[j] += api * bRow[j];
                    }
                }
            }
        }

        [Conditional("DEBUG")]
        private static void CheckSizes(int aLength, int aSize, int bLength, int bSize, int cLength, int cSize)
        {
            Debug.Assert(aLength >= aSize && bLength >= bSize && cLength >= cSize, "A matrix is smaller than its dimensions.");
        }
    }
}
