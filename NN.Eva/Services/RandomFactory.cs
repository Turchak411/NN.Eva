using System;

namespace NN.Eva.Services
{
    /// <summary>
    /// Random number generators of the library
    /// </summary>
    internal static class RandomFactory
    {
        /// <summary>
        /// Generator with the given seed, or (null) with a random one. Before, generators were created with
        /// new Random(DateTime.Now.Millisecond): only 1000 different seeds, and the generators created
        /// within one millisecond gave the same numbers
        /// </summary>
        internal static Random Create(int? seed = null)
        {
            return new Random(seed ?? Guid.NewGuid().GetHashCode());
        }
    }
}
