using System;
using System.Collections.Generic;

namespace NN.Eva.Layers
{
    /// <summary>
    /// Layer: several inputs and one output, the parameters, the forward and the backward passes
    /// </summary>
    /// <remarks>
    /// <para>
    /// The order of calls: <see cref="Build"/> with the shapes of the inputs, <see cref="Parameter.Initialize"/> of each
    /// parameter, <see cref="CreateState"/> for each pass, then <see cref="Forward"/> and <see cref="Backward"/> in this pass.
    /// </para>
    /// <para>
    /// The shapes in <see cref="Build"/> are the shapes of one example. The tensors in <see cref="Forward"/> and
    /// <see cref="Backward"/> have the batch as the first dimension: the input of an example of shape [784]
    /// is a tensor [batch, 784]. The batch can be smaller than in <see cref="CreateState"/>: the last batch of an epoch.
    /// </para>
    /// <para>
    /// <see cref="Forward"/> and <see cref="Backward"/> change neither the layer nor its parameters: the values of a pass
    /// are in its tensors, gradient buffers, <see cref="LayerState"/> and <see cref="PassContext"/>. So one layer runs
    /// in several passes and threads at once, if each pass has its own tensors, gradient buffers, state and context.
    /// <see cref="Parameter.Gradient"/> is one for all passes: the passes in parallel give their own buffers.
    /// <see cref="Build"/> is not thread-safe.
    /// </para>
    /// <para>
    /// Gradients (docs/IMPROVEMENTS.md, 5.2): the gradient by an input is overwritten, the gradient by a parameter
    /// is accumulated. The graph sums the gradients of a node used by several layers.
    /// </para>
    /// <para>
    /// A tensor that a layer writes must not overlap a tensor that it reads or another tensor that it writes:
    /// the output must not overlap the inputs, the gradient buffers must not overlap each other, the inputs, the output,
    /// the gradient by the output and the parameters.
    /// </para>
    /// <para>
    /// The interface does not change after 2.0. New abilities of the layers are new optional interfaces, which
    /// the model checks, and new members of the classes <see cref="PassContext"/>, <see cref="LayerState"/> and
    /// <see cref="Parameter"/>.
    /// </para>
    /// </remarks>
    public interface ILayer
    {
        /// <summary>
        /// Parameters, in a fixed order: the trainable ones and the buffers (<see cref="Parameter.Trainable"/>).
        /// Empty before <see cref="Build"/> for a layer that creates them there. A layer can list a parameter of another
        /// layer, for example the output layer of a language model uses the matrix of the embedding
        /// </summary>
        IReadOnlyList<Parameter> Parameters { get; }

        /// <summary>
        /// Checks the shapes of the inputs and returns the shape of the output, both for one example. On the first call
        /// a layer creates the parameters whose size depends on the inputs, for example the weights of a dense layer;
        /// a later call, for a layer used on several nodes, checks that the inputs fit these parameters.
        /// A call that throws changes nothing
        /// </summary>
        /// <param name="inputShapes">Shapes of the inputs of one example, without the batch</param>
        /// <returns>Shape of the output of one example, without the batch</returns>
        /// <exception cref="ArgumentNullException"><paramref name="inputShapes"/> or one of the shapes is null</exception>
        /// <exception cref="ArgumentException">The number or the shapes of the inputs do not fit the layer:
        /// the message names the layer, the expected and the actual shapes</exception>
        Shape Build(IReadOnlyList<Shape> inputShapes);

        /// <summary>
        /// Creates the intermediate values of one pass, for a batch of at most <paramref name="batchSize"/> examples.
        /// The pass creates them once and passes them to every <see cref="Forward"/> and <see cref="Backward"/>
        /// </summary>
        /// <param name="inputShapes">Shapes of the inputs of one example, as in <see cref="Build"/></param>
        /// <param name="batchSize">The largest number of examples in a batch</param>
        /// <returns>State of the pass, or null for a layer that keeps nothing between the forward and the backward passes</returns>
        /// <exception cref="ArgumentNullException"><paramref name="inputShapes"/> or one of the shapes is null</exception>
        /// <exception cref="ArgumentException">The shapes of the inputs do not fit the layer</exception>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="batchSize"/> is not positive</exception>
        /// <exception cref="InvalidOperationException">The layer is not built</exception>
        LayerState? CreateState(IReadOnlyList<Shape> inputShapes, int batchSize);

        /// <summary>
        /// Computes the output by the inputs. Overwrites <paramref name="output"/> and keeps in
        /// <paramref name="state"/> what <see cref="Backward"/> needs
        /// </summary>
        /// <param name="inputs">Inputs: the batch and the shape of one example</param>
        /// <param name="output">Output of the same batch</param>
        /// <param name="state">State from <see cref="CreateState"/> of this pass</param>
        /// <param name="context">Mode and generator of the random values of the pass</param>
        /// <exception cref="ArgumentNullException">An argument or an input is null, or the state is null for a layer
        /// that needs it</exception>
        /// <exception cref="ArgumentException">The number or the shapes of the tensors do not fit the layer, or the output
        /// overlaps an input</exception>
        /// <exception cref="InvalidOperationException">The layer is not built</exception>
        void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context);

        /// <summary>
        /// Computes the gradients by the inputs and by the parameters, after <see cref="Forward"/> with the same
        /// tensors, state and context
        /// </summary>
        /// <param name="inputs">Inputs of <see cref="Forward"/>, unchanged</param>
        /// <param name="output">Output of <see cref="Forward"/>, unchanged</param>
        /// <param name="outputGradient">Gradient of the loss by the output</param>
        /// <param name="inputGradients">Gradients by the inputs, in the order of <paramref name="inputs"/>. A layer
        /// overwrites them; null — the gradient by this input is not needed, and the layer does not compute it</param>
        /// <param name="parameterGradients">Gradients by the parameters, in the order of <see cref="Parameters"/>.
        /// A layer adds to them; null — the gradient is not needed: a frozen parameter or a buffer. Usually these are
        /// the <see cref="Parameter.Gradient"/>, but a pass can give its own buffers and sum them later</param>
        /// <param name="state">State from <see cref="CreateState"/> of this pass</param>
        /// <param name="context">Mode and generator of the random values of the pass</param>
        /// <exception cref="ArgumentNullException">An argument is null, or the state is null for a layer that needs it</exception>
        /// <exception cref="ArgumentException">The number or the shapes of the tensors do not fit the layer, or a gradient
        /// buffer overlaps another tensor</exception>
        /// <exception cref="InvalidOperationException">The layer is not built</exception>
        void Backward(
            IReadOnlyList<Tensor> inputs,
            Tensor output,
            Tensor outputGradient,
            IReadOnlyList<Tensor?> inputGradients,
            IReadOnlyList<Tensor?> parameterGradients,
            LayerState? state,
            PassContext context);
    }
}
