namespace NN.Eva.Losses
{
    /// <summary>
    /// Loss function: a scalar by the predicted values of a model and the expected ones, and its gradient
    /// by the predicted values. The library has the usual ones in <see cref="Loss"/>
    /// </summary>
    /// <remarks>
    /// <para>
    /// The first dimension of the tensors is the batch. The value is in double: its sums are accumulated in double
    /// (docs/GENERATIVE_PLAN.md, 0.4). The gradient is in float, as the other gradients.
    /// </para>
    /// <para>
    /// A loss must not change <c>predicted</c> and <c>expected</c>, and <see cref="Gradient"/> must overwrite the whole
    /// gradient. <see cref="GradientChecker.CheckLoss"/> checks the gradient and this contract.
    /// </para>
    /// </remarks>
    public interface ILoss
    {
        /// <summary>
        /// The value of the loss
        /// </summary>
        /// <param name="predicted">The predicted values: the output of the model</param>
        /// <param name="expected">The expected values: the targets</param>
        /// <returns>The value: for the losses of the library a mean by default (<see cref="LossReduction"/>)</returns>
        double Value(Tensor predicted, Tensor expected);

        /// <summary>
        /// Writes the gradient of the loss by the predicted values and returns the value of the loss: a step of training
        /// needs both, and they share the computation
        /// </summary>
        /// <param name="predicted">The predicted values: the output of the model</param>
        /// <param name="expected">The expected values: the targets</param>
        /// <param name="gradient">∂L/∂predicted, of the shape of <paramref name="predicted"/>: overwritten; it must not
        /// overlap the other tensors</param>
        /// <returns>The value, the same as <see cref="Value"/> gives</returns>
        double Gradient(Tensor predicted, Tensor expected, Tensor gradient);
    }
}
