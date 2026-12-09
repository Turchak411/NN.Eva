namespace NN.Eva.Layers
{
    /// <summary>
    /// Intermediate values of a layer in one pass, which the backward pass needs: for example the mask of dropout.
    /// A layer derives its own state and creates it in <see cref="ILayer.CreateState"/>
    /// </summary>
    /// <remarks>
    /// The state belongs to one pass: the passes of one layer in several threads have their own states. A state is
    /// created once for the largest batch and is used for every batch of the pass, so a step allocates nothing
    /// </remarks>
    public abstract class LayerState
    {
        /// <summary>
        /// For the states of the layers
        /// </summary>
        protected LayerState()
        {
        }
    }
}
