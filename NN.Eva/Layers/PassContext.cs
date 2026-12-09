using System;

namespace NN.Eva.Layers
{
    /// <summary>
    /// Mode of a pass: some layers work differently in training and in inference, for example dropout
    /// </summary>
    public enum PassMode
    {
        /// <summary>
        /// Training: the forward pass is followed by the backward pass
        /// </summary>
        Training,

        /// <summary>
        /// Inference: usually only the forward pass. <see cref="GradientChecker"/> also calls the backward pass in this mode,
        /// to check a layer that works differently in inference, for example a normalization with running statistics
        /// </summary>
        Inference,
    }

    /// <summary>
    /// What a pass gives to all its layers in <see cref="ILayer.Forward"/> and <see cref="ILayer.Backward"/>:
    /// the mode and the generator of the random values, for example for the mask of dropout
    /// </summary>
    /// <remarks>
    /// One context belongs to one pass, as its <see cref="LayerState"/>: the passes in several threads have their own
    /// contexts. The pass resets <see cref="Random"/> at the start of each step, so a step is reproducible by itself
    /// </remarks>
    public sealed class PassContext
    {
        /// <summary>
        /// Context of a pass
        /// </summary>
        /// <param name="mode">Training or inference</param>
        /// <param name="random">Generator of the random values of the pass</param>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="mode"/> is not a value of <see cref="PassMode"/></exception>
        /// <exception cref="ArgumentNullException"><paramref name="random"/> is null</exception>
        public PassContext(PassMode mode, RandomGenerator random)
        {
            if (mode != PassMode.Training && mode != PassMode.Inference)
            {
                throw new ArgumentOutOfRangeException(nameof(mode), mode, "Unknown mode of a pass.");
            }

            Mode = mode;
            Random = random ?? throw new ArgumentNullException(nameof(random));
        }

        /// <summary>
        /// Training or inference
        /// </summary>
        public PassMode Mode { get; }

        /// <summary>
        /// Generator of the random values of the pass
        /// </summary>
        public RandomGenerator Random { get; }
    }
}
