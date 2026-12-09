namespace NN.Eva.Layers
{
    /// <summary>
    /// How <see cref="Activation.Gelu(GeluApproximation)"/> computes Φ(x), as the argument approximate of nn.GELU in PyTorch
    /// </summary>
    public enum GeluApproximation
    {
        /// <summary>
        /// Exact: Φ(x) = ½·erfc(−x/√2)
        /// </summary>
        None,

        /// <summary>
        /// By tanh, as in GPT-2: Φ(x) ≈ ½·(1 + tanh(√(2/π)·(x + 0.044715·x³)))
        /// </summary>
        Tanh,
    }
}
