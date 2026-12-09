using System;
using System.Runtime.CompilerServices;

namespace NN.Eva
{
    /// <summary>
    /// Math functions of <see cref="float"/> for both platforms: MathF on net10.0; netstandard2.0 has no MathF,
    /// there the function of double is rounded to float. The results of the platforms may differ in the last bit
    /// </summary>
    internal static class FloatMath
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Exp(float x)
        {
#if NET
            return MathF.Exp(x);
#else
            return (float)Math.Exp(x);
#endif
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Log(float x)
        {
#if NET
            return MathF.Log(x);
#else
            return (float)Math.Log(x);
#endif
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Sqrt(float x)
        {
#if NET
            return MathF.Sqrt(x);
#else
            return (float)Math.Sqrt(x);
#endif
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Tanh(float x)
        {
#if NET
            return MathF.Tanh(x);
#else
            return (float)Math.Tanh(x);
#endif
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Pow(float x, float y)
        {
#if NET
            return MathF.Pow(x, y);
#else
            return (float)Math.Pow(x, y);
#endif
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Sin(float x)
        {
#if NET
            return MathF.Sin(x);
#else
            return (float)Math.Sin(x);
#endif
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Cos(float x)
        {
#if NET
            return MathF.Cos(x);
#else
            return (float)Math.Cos(x);
#endif
        }
    }
}
