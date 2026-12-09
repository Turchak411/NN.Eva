using System;
using System.Collections.Generic;

namespace NN.Eva.Layers
{
    /// <summary>
    /// Checks of the arguments of <see cref="ILayer"/> shared by the layers of the library: the same checks give
    /// the same messages, which name the layer by its <see cref="object.ToString"/>
    /// </summary>
    internal static class LayerChecks
    {
        /// <summary>
        /// The only item of <paramref name="items"/>: the shape or the tensor of the only input
        /// </summary>
        public static T GetSingleInput<T>(ILayer layer, IReadOnlyList<T> items, string paramName)
            where T : class
        {
            if (items == null)
            {
                throw new ArgumentNullException(paramName);
            }

            CheckCount(layer, items.Count, 1, "inputs", paramName);
            return items[0] ?? throw new ArgumentNullException(paramName, $"The input of {layer} is null.");
        }

        public static void CheckCount(ILayer layer, int count, int expected, string what, string paramName)
        {
            if (count != expected)
            {
                throw new ArgumentException($"The number of {what} of {layer} must be {expected}; it is {count}.", paramName);
            }
        }

        public static void CheckGradientShape(ILayer layer, Tensor? gradient, Shape expected, string what, string paramName)
        {
            if (gradient != null && gradient.Shape != expected)
            {
                throw new ArgumentException($"The gradient of {layer} by {what} must have the shape {expected}; it is {gradient.Shape}.", paramName);
            }
        }

        public static void CheckDisjoint(ILayer layer, Tensor? written, Tensor? read, string writtenName, string readName, string paramName)
        {
            if (written != null && read != null && written.Data.Overlaps(read.Data))
            {
                throw new ArgumentException($"In {layer}, {writtenName} overlaps {readName}: a tensor that a layer writes must not overlap the others.", paramName);
            }
        }
    }
}
