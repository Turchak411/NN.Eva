using System;
using System.Collections.Generic;
using System.Linq;
using NN.Eva.Layers;
using NN.Eva.Losses;
using NN.Eva.Optimizers;

namespace NN.Eva.Tests
{
    /// <summary>
    /// Layers in a chain, connected by hand: the minimal slice of training before the graph of a model
    /// (docs/GENERATIVE_PLAN.md, 1.8). The output of each layer is the input of the next one. All the tensors of a pass
    /// are created once, for a fixed batch, so a step reuses them
    /// </summary>
    internal sealed class ManualChain
    {
        private readonly ILayer[] _layers;
        private readonly Tensor[] _outputs;
        private readonly Tensor[] _outputGradients;
        private readonly LayerState?[] _states;
        private readonly Tensor[][] _inputs;
        private readonly Tensor?[][] _inputGradients;
        private readonly Tensor?[][] _parameterGradients;
        private readonly PassContext _context = new PassContext(PassMode.Training, new RandomGenerator(0));

        /// <summary>
        /// Builds the layers for the input of one example and initializes their parameters from <paramref name="seed"/>
        /// </summary>
        public ManualChain(Shape inputShape, int batchSize, long seed, params ILayer[] layers)
        {
            _layers = layers;
            _outputs = new Tensor[layers.Length];
            _outputGradients = new Tensor[layers.Length];
            _states = new LayerState?[layers.Length];
            _inputs = new Tensor[layers.Length][];
            _inputGradients = new Tensor?[layers.Length][];
            _parameterGradients = new Tensor?[layers.Length][];

            var random = new RandomGenerator(seed);
            Shape shape = inputShape;
            for (int index = 0; index < layers.Length; index++)
            {
                Shape[] inputShapes = { shape };
                shape = layers[index].Build(inputShapes);
                foreach (Parameter parameter in layers[index].Parameters)
                {
                    parameter.Initialize(random);
                }

                _states[index] = layers[index].CreateState(inputShapes, batchSize);
                var outputShape = new Shape(new[] { batchSize }.Concat(shape.Dimensions.ToArray()).ToArray());
                _outputs[index] = new Tensor(outputShape);
                _outputGradients[index] = new Tensor(outputShape);
                _inputs[index] = new Tensor[1];
                _inputGradients[index] = new Tensor?[1];
                _parameterGradients[index] = new Tensor?[layers[index].Parameters.Count];
            }

            Parameters = layers.SelectMany(layer => layer.Parameters).ToArray();
        }

        /// <summary>
        /// The parameters of all the layers, in the order of the layers
        /// </summary>
        public IReadOnlyList<Parameter> Parameters { get; }

        /// <summary>
        /// The output of the last layer after <see cref="Forward"/>
        /// </summary>
        public Tensor Output => _outputs[_outputs.Length - 1];

        /// <summary>
        /// The forward pass of the batch
        /// </summary>
        public Tensor Forward(Tensor input)
        {
            for (int index = 0; index < _layers.Length; index++)
            {
                _inputs[index][0] = index == 0 ? input : _outputs[index - 1];
                _layers[index].Forward(_inputs[index], _outputs[index], _states[index], _context);
            }

            return Output;
        }

        /// <summary>
        /// One step of training: the forward pass, the gradient of the loss, the backward pass, the step of the optimizer
        /// and the zeroing of the gradients. Returns the loss before the step
        /// </summary>
        public double TrainStep(Tensor input, Tensor expected, ILoss loss, IOptimizer optimizer)
        {
            Forward(input);
            double value = loss.Gradient(Output, expected, _outputGradients[_layers.Length - 1]);
            for (int index = _layers.Length - 1; index >= 0; index--)
            {
                // The gradient by the input of the first layer is not needed
                _inputGradients[index][0] = index == 0 ? null : _outputGradients[index - 1];
                IReadOnlyList<Parameter> parameters = _layers[index].Parameters;
                for (int p = 0; p < parameters.Count; p++)
                {
                    _parameterGradients[index][p] = parameters[p].Trainable && !parameters[p].Frozen ? parameters[p].Gradient : null;
                }

                _layers[index].Backward(
                    _inputs[index], _outputs[index], _outputGradients[index], _inputGradients[index], _parameterGradients[index], _states[index], _context);
            }

            optimizer.Step(Parameters);
            foreach (Parameter parameter in Parameters)
            {
                parameter.ZeroGradient();
            }

            return value;
        }
    }
}
