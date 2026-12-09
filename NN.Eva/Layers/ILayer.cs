using System;
using System.Collections.Generic;

namespace NN.Eva.Layers
{
    /// <summary>
    /// Layer: several inputs and one output, the parameters, the forward and the backward passes
    /// </summary>
    /// <remarks>
    /// <para>
    /// The order of calls: <see cref="Build"/> with the shapes of the inputs, <see cref="Initialize"/>,
    /// <see cref="CreateState"/> for each pass, then <see cref="Forward"/> and <see cref="Backward"/> in this pass.
    /// </para>
    /// <para>
    /// The shapes in <see cref="Build"/> are the shapes of one example. The tensors in <see cref="Forward"/> and
    /// <see cref="Backward"/> have the batch as the first dimension: the input of an example of shape [784]
    /// is a tensor [batch, 784]. The batch can be smaller than in <see cref="CreateState"/>: the last batch of an epoch.
    /// </para>
    /// <para>
    /// The layer keeps only its parameters and its settings. The values of a pass are in its tensors and its
    /// <see cref="LayerState"/>, so one layer runs in several passes and threads at once, if each has its own tensors
    /// and state. <see cref="Build"/> and <see cref="Initialize"/> are not thread-safe.
    /// </para>
    /// <para>
    /// Gradients (docs/IMPROVEMENTS.md, 5.2): the gradient by an input is overwritten, the gradient by a parameter
    /// is accumulated. The graph sums the gradients of a node used by several layers.
    /// </para>
    /// </remarks>
    public interface ILayer
    {
        /// <summary>
        /// Trainable parameters, in a fixed order. Empty before <see cref="Build"/> for a layer that creates them there
        /// </summary>
        IReadOnlyList<Parameter> Parameters { get; }

        /// <summary>
        /// Checks the shapes of the inputs and returns the shape of the output, both for one example. On the first call
        /// a layer creates the parameters whose size depends on the inputs, for example the weights of a dense layer;
        /// a later call, for a layer used on several nodes, checks that the inputs fit these parameters
        /// </summary>
        /// <param name="inputShapes">Shapes of the inputs of one example, without the batch</param>
        /// <returns>Shape of the output of one example, without the batch</returns>
        /// <exception cref="ArgumentNullException"><paramref name="inputShapes"/> or one of the shapes is null</exception>
        /// <exception cref="ArgumentException">The number or the shapes of the inputs do not fit the layer:
        /// the message names the expected and the actual shapes</exception>
        Shape Build(IReadOnlyList<Shape> inputShapes);

        /// <summary>
        /// Sets the values of the parameters by their initializers, in the order of <see cref="Parameters"/>.
        /// A parameter initialized by zeros or by a constant takes no numbers from <paramref name="random"/>
        /// </summary>
        /// <param name="random">Generator of the random values</param>
        /// <exception cref="ArgumentNullException"><paramref name="random"/> is null</exception>
        /// <exception cref="InvalidOperationException">The layer is not built: <see cref="Build"/> was not called</exception>
        void Initialize(RandomGenerator random);

        /// <summary>
        /// Creates the intermediate values of one pass, for a batch of at most <paramref name="batchSize"/> examples.
        /// The pass creates them once and passes them to every <see cref="Forward"/> and <see cref="Backward"/>
        /// </summary>
        /// <param name="inputShapes">Shapes of the inputs of one example, as in <see cref="Build"/></param>
        /// <param name="batchSize">The largest number of examples in a batch</param>
        /// <returns>State of the pass, or null for a layer that keeps nothing between the forward and the backward passes</returns>
        /// <exception cref="ArgumentNullException"><paramref name="inputShapes"/> is null</exception>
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
        /// <exception cref="ArgumentNullException">An argument or an input is null, or the state is null for a layer
        /// that needs it</exception>
        /// <exception cref="ArgumentException">The number or the shapes of the tensors do not fit the layer</exception>
        void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state);

        /// <summary>
        /// Computes the gradients by the inputs and by the parameters, after <see cref="Forward"/> with the same
        /// tensors and state
        /// </summary>
        /// <param name="inputs">Inputs of <see cref="Forward"/>, unchanged</param>
        /// <param name="output">Output of <see cref="Forward"/>, unchanged</param>
        /// <param name="outputGradient">Gradient of the loss by the output</param>
        /// <param name="inputGradients">Gradients by the inputs, in the order of <paramref name="inputs"/>. A layer
        /// overwrites them; null — the gradient by this input is not needed, and the layer does not compute it</param>
        /// <param name="parameterGradients">Gradients by the parameters, in the order of <see cref="Parameters"/>.
        /// A layer adds to them; null — the gradient is not needed, for example of a frozen parameter. Usually these are
        /// the <see cref="Parameter.Gradient"/>, but a pass can give its own buffers and sum them later</param>
        /// <param name="state">State from <see cref="CreateState"/> of this pass</param>
        /// <exception cref="ArgumentNullException">An argument is null, or the state is null for a layer that needs it</exception>
        /// <exception cref="ArgumentException">The number or the shapes of the tensors do not fit the layer</exception>
        void Backward(
            IReadOnlyList<Tensor> inputs,
            Tensor output,
            Tensor outputGradient,
            IReadOnlyList<Tensor?> inputGradients,
            IReadOnlyList<Tensor?> parameterGradients,
            LayerState? state);
    }
}
