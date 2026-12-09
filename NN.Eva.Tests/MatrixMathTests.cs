using System;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    public class MatrixMathTests
    {
        // Small integers: every sum is exact in float, so the result equals the reference exactly
        private static readonly int[][] Sizes =
        {
            new[] { 1, 1, 1 },
            new[] { 1, 5, 1 },
            new[] { 2, 3, 4 },
            new[] { 4, 1, 3 },
            new[] { 7, 5, 6 },
            new[] { 3, 9, 1 },
        };

        [TestCaseSource(nameof(Sizes))]
        public void Multiply_EqualsReference(int m, int k, int n)
        {
            var random = new RandomGenerator(m * 100 + k * 10 + n);
            float[] a = Integers(m * k, random);
            float[] b = Integers(k * n, random);

            Check(m, n, random, (c, accumulate) => MatrixMath.Multiply(a, b, c, m, k, n, accumulate),
                (i, j) => Sum(k, p => a[i * k + p] * b[p * n + j]));
        }

        [TestCaseSource(nameof(Sizes))]
        public void MultiplyTransposedB_EqualsReference(int m, int k, int n)
        {
            var random = new RandomGenerator(m * 100 + k * 10 + n + 1);
            float[] a = Integers(m * k, random);
            float[] b = Integers(n * k, random);

            Check(m, n, random, (c, accumulate) => MatrixMath.MultiplyTransposedB(a, b, c, m, k, n, accumulate),
                (i, j) => Sum(k, p => a[i * k + p] * b[j * k + p]));
        }

        [TestCaseSource(nameof(Sizes))]
        public void MultiplyTransposedA_EqualsReference(int m, int k, int n)
        {
            var random = new RandomGenerator(m * 100 + k * 10 + n + 2);
            float[] a = Integers(k * m, random);
            float[] b = Integers(k * n, random);

            Check(m, n, random, (c, accumulate) => MatrixMath.MultiplyTransposedA(a, b, c, m, k, n, accumulate),
                (i, j) => Sum(k, p => a[p * m + i] * b[p * n + j]));
        }

        [Test]
        public void Multiply_LongerSpans_TouchesOnlyTheMatrix()
        {
            float[] a = { 1, 2, 3, 4, 100 };          // [2, 2] and an extra element
            float[] b = { 5, 6, 7, 8, 100 };
            float[] c = { 9, 9, 9, 9, -1, -1 };

            MatrixMath.Multiply(a, b, c, 2, 2, 2, accumulate: false);

            Assert.That(c, Is.EqualTo(new float[] { 19, 22, 43, 50, -1, -1 }));
        }

        private static void Check(int m, int n, RandomGenerator random, Action<float[], bool> multiply, Func<int, int, float> reference)
        {
            float[] expected = new float[m * n];
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    expected[i * n + j] = reference(i, j);
                }
            }

            // Without accumulation the old values of C are overwritten
            float[] c = Integers(m * n, random);
            multiply(c, false);
            Assert.That(c, Is.EqualTo(expected));

            // With accumulation the product is added to C
            float[] initial = Integers(m * n, random);
            c = (float[])initial.Clone();
            multiply(c, true);
            for (int index = 0; index < c.Length; index++)
            {
                expected[index] += initial[index];
            }

            Assert.That(c, Is.EqualTo(expected));
        }

        private static float Sum(int count, Func<int, float> term)
        {
            float sum = 0;
            for (int p = 0; p < count; p++)
            {
                sum += term(p);
            }

            return sum;
        }

        private static float[] Integers(int count, RandomGenerator random)
        {
            float[] values = new float[count];
            for (int index = 0; index < count; index++)
            {
                values[index] = random.NextInt(-4, 5);
            }

            return values;
        }
    }
}
