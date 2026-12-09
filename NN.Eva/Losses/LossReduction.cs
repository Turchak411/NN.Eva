namespace NN.Eva.Losses
{
    /// <summary>
    /// How a loss of the library reduces the losses of its terms to one value: the terms are the elements, and for
    /// <see cref="Loss.CrossEntropy()"/> the positions, which have one class index each
    /// </summary>
    public enum LossReduction
    {
        /// <summary>
        /// The mean over all terms: over the batch and the positions. The default: the value and the gradients
        /// do not depend on the size of the batch
        /// </summary>
        Mean,

        /// <summary>
        /// The sum over all terms
        /// </summary>
        Sum,

        /// <summary>
        /// The sum over the terms of each example, the mean over the batch (the first dimension): for example
        /// the reconstruction of a VAE, the sum over the pixels of an image
        /// </summary>
        SumPerExample,
    }
}
