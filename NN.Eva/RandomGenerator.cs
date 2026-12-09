using System;
using System.Runtime.CompilerServices;

namespace NN.Eva
{
    /// <summary>
    /// Generator of random numbers: xoshiro256** (Blackman and Vigna) with the state made by SplitMix64 from a seed
    /// </summary>
    /// <remarks>
    /// <para>
    /// The same seed gives the same sequence on every platform and runtime: .NET Framework, .NET, Mono and Unity.
    /// The generator uses integer arithmetic, and the normal distribution uses only addition, multiplication, division
    /// and the square root of <see cref="double"/>, which IEEE 754 defines exactly. <see cref="Random"/> does not give
    /// this: its algorithm differs between the versions of .NET.
    /// </para>
    /// <para>
    /// Derived streams: <see cref="DeriveSeed(long, long)"/> makes the seed of an independent stream from a seed and
    /// a key, for example the number of the step, and <see cref="Reset(long)"/> restarts a generator at it. Neither
    /// allocates memory, so a pass can keep one generator and restart it on every step.
    /// </para>
    /// <para>
    /// The state of a generator can't be saved. Reproducible training, including training resumed from a checkpoint,
    /// therefore restarts the generator of a step at the beginning of every step, for example with
    /// <c>Reset(DeriveSeed(seed, purpose, step))</c>, and does not carry it over from step to step: then the numbers of
    /// a step depend only on the seed and the number of the step.
    /// </para>
    /// <para>The generator is not thread-safe: every thread uses its own generator, for example of a derived stream.</para>
    /// </remarks>
    public sealed class RandomGenerator
    {
        /// <summary>
        /// 2^64 / φ: the increment of SplitMix64
        /// </summary>
        private const ulong GoldenGamma = 0x9E3779B97F4A7C15;

        /// <summary>
        /// 2^-24 and 2^-53: an integer of 24 or 53 random bits times it is a uniform float or double in [0, 1)
        /// </summary>
        private const float FloatUnit = 1f / (1 << 24);
        private const double DoubleUnit = 1.0 / (1L << 53);

        /// <summary>
        /// √2 and ln 2 rounded to double: for <see cref="DeterministicLog(double)"/>
        /// </summary>
        private const double Sqrt2 = 1.4142135623730951;
        private const double Ln2 = 0.69314718055994531;

        private ulong _s0;
        private ulong _s1;
        private ulong _s2;
        private ulong _s3;

        /// <summary>
        /// The polar method makes normal numbers in pairs: the second one is returned by the next call
        /// </summary>
        private bool _hasSpareNormal;
        private double _spareNormal;

        /// <summary>
        /// Generator of the stream of the seed
        /// </summary>
        public RandomGenerator(long seed)
        {
            Reset(seed);
        }

        /// <summary>
        /// Generator with the given state of xoshiro256**: for the tests against the reference implementation
        /// </summary>
        internal RandomGenerator(ulong s0, ulong s1, ulong s2, ulong s3)
        {
            if ((s0 | s1 | s2 | s3) == 0)
            {
                throw new ArgumentException("The state of xoshiro256** must not be all zeros.");
            }

            _s0 = s0;
            _s1 = s1;
            _s2 = s2;
            _s3 = s3;
        }

        /// <summary>
        /// Restarts the generator at the beginning of the stream of the seed, as a new <see cref="RandomGenerator"/>
        /// with this seed. Allocates nothing
        /// </summary>
        public void Reset(long seed)
        {
            // The state - four outputs of SplitMix64, as the authors of xoshiro recommend. They are four values
            // of a bijection at four different points, so at most one of them is zero and the state is never all zeros
            ulong x = unchecked((ulong)seed);
            _s0 = SplitMix64(ref x);
            _s1 = SplitMix64(ref x);
            _s2 = SplitMix64(ref x);
            _s3 = SplitMix64(ref x);

            _hasSpareNormal = false;
            _spareNormal = 0;
        }

        /// <summary>
        /// Seed of the stream derived from the seed by the key. Neighbouring keys, for example the numbers of the steps,
        /// give unrelated streams; different keys of one seed give different seeds
        /// </summary>
        /// <remarks>
        /// The derivation can be repeated: (seed, step, block) is <c>DeriveSeed(DeriveSeed(seed, step), block)</c>.
        /// Different uses of one seed, for example shuffling by the number of the epoch and dropout by the number of
        /// the step, take a different first key, so that the epoch 3 and the step 3 do not get the same stream
        /// </remarks>
        public static long DeriveSeed(long seed, long key)
        {
            // Both steps are bijections: for a fixed seed different keys give different seeds,
            // and Mix makes the outputs of neighbouring inputs unrelated
            return unchecked((long)Mix(Mix((ulong)seed + GoldenGamma) + (ulong)key * GoldenGamma));
        }

        /// <summary>
        /// Seed of the stream derived from the seed by two keys: <c>DeriveSeed(DeriveSeed(seed, key1), key2)</c>
        /// </summary>
        public static long DeriveSeed(long seed, long key1, long key2)
        {
            return DeriveSeed(DeriveSeed(seed, key1), key2);
        }

        /// <summary>
        /// 64 random bits: the next output of xoshiro256**
        /// </summary>
        public ulong NextUInt64()
        {
            ulong result = RotateLeft(_s1 * 5, 7) * 9;
            ulong t = _s1 << 17;

            _s2 ^= _s0;
            _s3 ^= _s1;
            _s1 ^= _s2;
            _s0 ^= _s3;
            _s2 ^= t;
            _s3 = RotateLeft(_s3, 45);

            return result;
        }

        /// <summary>
        /// Uniform integer in [0, <paramref name="maxExclusive"/>)
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="maxExclusive"/> is not positive</exception>
        public int NextInt(int maxExclusive)
        {
            if (maxExclusive <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(maxExclusive), maxExclusive, "The upper bound must be positive.");
            }

            return (int)NextBounded((uint)maxExclusive);
        }

        /// <summary>
        /// Uniform integer in [<paramref name="minInclusive"/>, <paramref name="maxExclusive"/>)
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="maxExclusive"/> is not greater than
        /// <paramref name="minInclusive"/></exception>
        public int NextInt(int minInclusive, int maxExclusive)
        {
            if (maxExclusive <= minInclusive)
            {
                throw new ArgumentOutOfRangeException(nameof(maxExclusive), maxExclusive,
                                                      $"The upper bound must be greater than the lower bound {minInclusive}.");
            }

            // The width of the range fits uint even for [int.MinValue, int.MaxValue)
            uint range = unchecked((uint)maxExclusive - (uint)minInclusive);
            return unchecked((int)((uint)minInclusive + NextBounded(range)));
        }

        /// <summary>
        /// Uniform float in [0, 1): a multiple of 2^-24, every one of the 2^24 values with the same probability
        /// </summary>
        public float NextFloat()
        {
            return (NextUInt64() >> 40) * FloatUnit;
        }

        /// <summary>
        /// Uniform float in [<paramref name="minInclusive"/>, <paramref name="maxExclusive"/>)
        /// </summary>
        /// <exception cref="ArgumentException">A bound is not finite, or <paramref name="maxExclusive"/> is not greater
        /// than <paramref name="minInclusive"/></exception>
        public float NextFloat(float minInclusive, float maxExclusive)
        {
            CheckRange(minInclusive, maxExclusive);

            return NextFloatInRange(minInclusive, maxExclusive);
        }

        /// <summary>
        /// Uniform double in [0, 1): a multiple of 2^-53
        /// </summary>
        public double NextDouble()
        {
            return (NextUInt64() >> 11) * DoubleUnit;
        }

        /// <summary>
        /// Number of the standard normal distribution: mean 0, standard deviation 1
        /// </summary>
        /// <remarks>
        /// The polar method of Marsaglia makes the numbers in pairs: every second call returns the number made
        /// by the previous one. It consumes a random count of 64-bit outputs, so a sequence that mixes
        /// <see cref="NextNormal()"/> with other methods is reproducible only as a whole
        /// </remarks>
        public float NextNormal()
        {
            return (float)NextStandardNormal();
        }

        /// <summary>
        /// Number of the normal distribution with the mean and the standard deviation
        /// </summary>
        /// <exception cref="ArgumentException">The mean is not finite</exception>
        /// <exception cref="ArgumentOutOfRangeException">The standard deviation is negative or not finite</exception>
        public float NextNormal(float mean, float standardDeviation)
        {
            CheckNormal(mean, standardDeviation);

            return (float)(mean + standardDeviation * NextStandardNormal());
        }

        /// <summary>
        /// Fills the span with uniform numbers in [<paramref name="minInclusive"/>, <paramref name="maxExclusive"/>):
        /// the same numbers as the same count of calls of <see cref="NextFloat(float, float)"/>
        /// </summary>
        /// <exception cref="ArgumentException">A bound is not finite, or <paramref name="maxExclusive"/> is not greater
        /// than <paramref name="minInclusive"/></exception>
        public void FillUniform(Span<float> destination, float minInclusive, float maxExclusive)
        {
            CheckRange(minInclusive, maxExclusive);

            for (int i = 0; i < destination.Length; i++)
            {
                destination[i] = NextFloatInRange(minInclusive, maxExclusive);
            }
        }

        /// <summary>
        /// Fills the span with numbers of the normal distribution: the same numbers as the same count of calls of
        /// <see cref="NextNormal(float, float)"/>
        /// </summary>
        /// <exception cref="ArgumentException">The mean is not finite</exception>
        /// <exception cref="ArgumentOutOfRangeException">The standard deviation is negative or not finite</exception>
        public void FillNormal(Span<float> destination, float mean, float standardDeviation)
        {
            CheckNormal(mean, standardDeviation);

            for (int i = 0; i < destination.Length; i++)
            {
                destination[i] = (float)(mean + standardDeviation * NextStandardNormal());
            }
        }

        /// <summary>
        /// Puts the values into a uniformly random order (Fisher–Yates)
        /// </summary>
        public void Shuffle<T>(Span<T> values)
        {
            for (int i = values.Length - 1; i > 0; i--)
            {
                int j = (int)NextBounded((uint)i + 1);
                (values[i], values[j]) = (values[j], values[i]);
            }
        }

        /// <summary>
        /// Natural logarithm of a positive normal finite double by addition, multiplication and division only:
        /// unlike <see cref="Math.Log(double)"/>, the result does not depend on the runtime and its C library.
        /// The error is within a few units in the last place
        /// </summary>
        internal static double DeterministicLog(double x)
        {
            // x = m · 2^e with m in [√½, √2): m - 1 is exact, and t = (m - 1) / (m + 1) is within ±0.1716
            long bits = BitConverter.DoubleToInt64Bits(x);
            int exponent = (int)((bits >> 52) & 0x7FF) - 1023;
            double m = BitConverter.Int64BitsToDouble((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
            if (m > Sqrt2)
            {
                m *= 0.5;
                exponent++;
            }

            // ln m = 2 · atanh t = 2 · (t + t³/3 + t⁵/5 + ...): with t² ≤ 0.0295 the terms up to t²³/23 reach 2^-53
            double t = (m - 1) / (m + 1);
            double t2 = t * t;
            double series = 1.0 / 23;
            series = series * t2 + 1.0 / 21;
            series = series * t2 + 1.0 / 19;
            series = series * t2 + 1.0 / 17;
            series = series * t2 + 1.0 / 15;
            series = series * t2 + 1.0 / 13;
            series = series * t2 + 1.0 / 11;
            series = series * t2 + 1.0 / 9;
            series = series * t2 + 1.0 / 7;
            series = series * t2 + 1.0 / 5;
            series = series * t2 + 1.0 / 3;
            series = series * t2 + 1;

            return exponent * Ln2 + 2 * t * series;
        }

        /// <summary>
        /// The next number of the standard normal distribution: the polar method of Marsaglia. Internal for the tests:
        /// they check the bits of the double before the rounding to float, which hides a difference in the last bits
        /// </summary>
        internal double NextStandardNormal()
        {
            if (_hasSpareNormal)
            {
                _hasSpareNormal = false;
                return _spareNormal;
            }

            double u;
            double v;
            double s;
            do
            {
                // Multiples of 2^-52 in [-1, 1): exact
                u = NextDouble() * 2 - 1;
                v = NextDouble() * 2 - 1;
                s = u * u + v * v;
            }
            while (s >= 1 || s == 0);

            // s is at least 2^-104, a normal double: DeterministicLog accepts it
            double factor = Math.Sqrt(-2 * DeterministicLog(s) / s);

            _spareNormal = v * factor;
            _hasSpareNormal = true;
            return u * factor;
        }

        private float NextFloatInRange(float minInclusive, float maxExclusive)
        {
            while (true)
            {
                // In double the width of the range does not overflow. Rounding to float may give maxExclusive:
                // then the number is drawn again, which keeps the distribution uniform on the rest of the range
                float value = (float)(minInclusive + ((double)maxExclusive - minInclusive) * NextFloat());
                if (value < maxExclusive)
                {
                    return value;
                }
            }
        }

        /// <summary>
        /// Uniform integer in [0, range) without bias: the method of Lemire with rejection
        /// </summary>
        private uint NextBounded(uint range)
        {
            ulong product = (ulong)NextUInt32() * range;
            uint low = (uint)product;

            if (low < range)
            {
                // 2^32 mod range: so many of the low values would make the result biased
                uint threshold = unchecked(0u - range) % range;
                while (low < threshold)
                {
                    product = (ulong)NextUInt32() * range;
                    low = (uint)product;
                }
            }

            return (uint)(product >> 32);
        }

        private uint NextUInt32()
        {
            return (uint)(NextUInt64() >> 32);
        }

        private static void CheckRange(float minInclusive, float maxExclusive)
        {
            if (float.IsNaN(minInclusive) || float.IsInfinity(minInclusive))
            {
                throw new ArgumentException($"The lower bound {minInclusive} is not finite.", nameof(minInclusive));
            }

            if (float.IsNaN(maxExclusive) || float.IsInfinity(maxExclusive))
            {
                throw new ArgumentException($"The upper bound {maxExclusive} is not finite.", nameof(maxExclusive));
            }

            if (maxExclusive <= minInclusive)
            {
                throw new ArgumentException($"The upper bound {maxExclusive} must be greater than the lower bound {minInclusive}.",
                                            nameof(maxExclusive));
            }
        }

        private static void CheckNormal(float mean, float standardDeviation)
        {
            if (float.IsNaN(mean) || float.IsInfinity(mean))
            {
                throw new ArgumentException($"The mean {mean} is not finite.", nameof(mean));
            }

            // !(x >= 0) is true for NaN as well
            if (!(standardDeviation >= 0) || float.IsInfinity(standardDeviation))
            {
                throw new ArgumentOutOfRangeException(nameof(standardDeviation), standardDeviation,
                                                      "The standard deviation must be finite and not negative.");
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ulong RotateLeft(ulong x, int k)
        {
            return (x << k) | (x >> (64 - k));
        }

        /// <summary>
        /// The next output of SplitMix64 (Steele, Lea and Flood)
        /// </summary>
        internal static ulong SplitMix64(ref ulong state)
        {
            state = unchecked(state + GoldenGamma);
            return Mix(state);
        }

        /// <summary>
        /// The finalizer of SplitMix64: a bijection of 64-bit integers in which every input bit changes about half of the output bits
        /// </summary>
        private static ulong Mix(ulong z)
        {
            unchecked
            {
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EB;
                return z ^ (z >> 31);
            }
        }
    }
}
