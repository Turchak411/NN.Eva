using System;
using System.Linq;

namespace NN.Eva.Extensions
{
    /// <summary>
    /// Helper of the RL agent of previous versions. The library no longer uses it
    /// </summary>
    [Obsolete("A helper that got into IntelliSense of every double[]; the library no longer uses it. Use LINQ: first.Concat(second).ToArray(). Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
    public static class ArrayExtension
    {
        /// <summary>
        /// Concatinate second array to first array
        /// </summary>
        /// <param name="baseArray"></param>
        /// <param name="concatedArray"></param>
        /// <returns></returns>
        public static double[] ConcatArray(this double[] baseArray, double[] concatedArray)
        {
            return baseArray.Concat(concatedArray).ToArray();
        }
    }
}
