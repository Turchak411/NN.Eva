using System;
using System.Collections.Generic;

namespace NN.Eva.Layers
{
    /// <summary>
    /// Fully connected layer: y = x·Wᵀ + b over the last dimension of the input. The input has the batch as the first
    /// dimension and any rank from 2: [batch, inputs] gives [batch, units], [batch, time, inputs] gives [batch, time, units]
    /// </summary>
    /// <remarks>
    /// The weights are [units, inputs], as nn.Linear of PyTorch, the biases are [units]. The number of inputs is the last
    /// dimension of the input in <see cref="Build"/>: the parameters are created there. The layer keeps no state between
    /// the forward and the backward passes. The forward and the backward passes allocate nothing
    /// </remarks>
    public sealed class Dense : ILayer
    {
        private Parameter? _weights;
        private Parameter? _bias;
        private IReadOnlyList<Parameter> _parameters = Array.AsReadOnly(Array.Empty<Parameter>());

        /// <summary>
        /// Dense layer with <paramref name="units"/> outputs
        /// </summary>
        /// <param name="units">Number of outputs: the last dimension of the output</param>
        /// <param name="weightInitializer">Initializer of the weights, <see cref="Initializer.XavierUniform"/> if null</param>
        /// <param name="biasInitializer">Initializer of the biases, <see cref="Initializer.Zeros"/> if null</param>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="units"/> is not positive</exception>
        public Dense(int units, Initializer? weightInitializer = null, Initializer? biasInitializer = null)
        {
            if (units <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(units), units, "The number of units must be positive.");
            }

            Units = units;
            WeightInitializer = weightInitializer ?? Initializer.XavierUniform();
            BiasInitializer = biasInitializer ?? Initializer.Zeros;
        }

        /// <summary>
        /// Number of outputs
        /// </summary>
        public int Units { get; }

        /// <summary>
        /// Number of inputs: the last dimension of the input, 0 before <see cref="Build"/>
        /// </summary>
        public int Inputs { get; private set; }

        /// <summary>
        /// Initializer of the weights: fan-in is the number of inputs, fan-out is the number of units
        /// </summary>
        public Initializer WeightInitializer { get; }

        /// <summary>
        /// Initializer of the biases, with the fan-in and the fan-out of the weights
        /// </summary>
        public Initializer BiasInitializer { get; }

        /// <summary>
        /// Weights [units, inputs], named "weights"
        /// </summary>
        /// <exception cref="InvalidOperationException">The layer is not built</exception>
        public Parameter Weights => _weights ?? throw NotBuilt();

        /// <summary>
        /// Biases [units], named "bias"
        /// </summary>
        /// <exception cref="InvalidOperationException">The layer is not built</exception>
        public Parameter Bias => _bias ?? throw NotBuilt();

        /// <summary>
        /// The weights and the biases, in this order; empty before <see cref="Build"/>
        /// </summary>
        public IReadOnlyList<Parameter> Parameters => _parameters;

        /// <inheritdoc/>
        /// <remarks>
        /// One input of any rank. The first call creates the parameters of zeros for the last dimension of the input,
        /// with <see cref="WeightInitializer"/> and <see cref="BiasInitializer"/>; a later call checks that the last
        /// dimension is the same. The output has the shape of the input with <see cref="Units"/> as the last dimension
        /// </remarks>
        public Shape Build(IReadOnlyList<Shape> inputShapes)
        {
            Shape inputShape = GetSingleInput(inputShapes, nameof(inputShapes));
            if (_weights != null)
            {
                CheckInputs(inputShape, nameof(inputShapes));
                return GetOutputShape(inputShape, nameof(inputShapes));
            }

            // Everything that can throw comes before the layer changes
            int inputs = inputShape[inputShape.Rank - 1];
            Shape outputShape = GetOutputShape(inputShape, nameof(inputShapes));
            Shape weightShape;
            try
            {
                weightShape = new Shape(Units, inputs);
            }
            catch (ArgumentException exception)
            {
                throw new ArgumentException($"{this} cannot take the input {inputShape}: {exception.Message}", nameof(inputShapes), exception);
            }

            var weights = new Parameter("weights", weightShape, WeightInitializer, inputs, Units);
            var bias = new Parameter("bias", new Shape(Units), BiasInitializer, inputs, Units);
            _weights = weights;
            _bias = bias;
            _parameters = Array.AsReadOnly(new[] { weights, bias });
            Inputs = inputs;
            return outputShape;
        }

        /// <inheritdoc/>
        /// <returns>Null: the layer keeps no state</returns>
        public LayerState? CreateState(IReadOnlyList<Shape> inputShapes, int batchSize)
        {
            Shape inputShape = GetSingleInput(inputShapes, nameof(inputShapes));
            if (batchSize <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "The size of a batch must be positive.");
            }

            if (_weights == null)
            {
                throw NotBuilt();
            }

            CheckInputs(inputShape, nameof(inputShapes));
            return null;
        }

        /// <inheritdoc/>
        public void Forward(IReadOnlyList<Tensor> inputs, Tensor output, LayerState? state, PassContext context)
        {
            Tensor input = GetSingleInput(inputs, nameof(inputs));
            if (output == null)
            {
                throw new ArgumentNullException(nameof(output));
            }

            if (context == null)
            {
                throw new ArgumentNullException(nameof(context));
            }

            Parameter weights = Weights;
            Parameter bias = Bias;
            int rows = CheckShapes(input, output, nameof(inputs), nameof(output));
            CheckDisjoint(output, input, "the output", "the input", nameof(output));
            CheckDisjoint(output, weights.Value, "the output", "the weights", nameof(output));
            CheckDisjoint(output, bias.Value, "the output", "the biases", nameof(output));

            MatrixMath.MultiplyTransposedB(input.Data, weights.Value.Data, output.Data, rows, Inputs, Units, accumulate: false);

            Span<float> y = output.Data;
            ReadOnlySpan<float> b = bias.Value.Data;
            for (int row = 0; row < rows; row++)
            {
                Span<float> yRow = y.Slice(row * Units, Units);
                for (int unit = 0; unit < Units; unit++)
                {
                    yRow[unit] += b[unit];
                }
            }
        }

        /// <inheritdoc/>
        /// <remarks>
        /// The gradient by the weights is Gᵀ·X, by the biases — the sum of G over the rows in double, by the input — G·W.
        /// Each element of the gradient of a parameter is summed over the batch first and then added to the buffer once
        /// </remarks>
        public void Backward(
            IReadOnlyList<Tensor> inputs,
            Tensor output,
            Tensor outputGradient,
            IReadOnlyList<Tensor?> inputGradients,
            IReadOnlyList<Tensor?> parameterGradients,
            LayerState? state,
            PassContext context)
        {
            Tensor input = GetSingleInput(inputs, nameof(inputs));
            if (output == null)
            {
                throw new ArgumentNullException(nameof(output));
            }

            if (outputGradient == null)
            {
                throw new ArgumentNullException(nameof(outputGradient));
            }

            if (inputGradients == null)
            {
                throw new ArgumentNullException(nameof(inputGradients));
            }

            if (parameterGradients == null)
            {
                throw new ArgumentNullException(nameof(parameterGradients));
            }

            if (context == null)
            {
                throw new ArgumentNullException(nameof(context));
            }

            Parameter weights = Weights;
            int rows = CheckShapes(input, output, nameof(inputs), nameof(output));
            if (outputGradient.Shape != output.Shape)
            {
                throw new ArgumentException(
                    $"The gradient by the output of {this} must have the shape of the output {output.Shape}; it is {outputGradient.Shape}.",
                    nameof(outputGradient));
            }

            CheckCount(inputGradients.Count, 1, "gradients by the inputs", nameof(inputGradients));
            CheckCount(parameterGradients.Count, 2, "gradients by the parameters", nameof(parameterGradients));

            Tensor? inputGradient = inputGradients[0];
            Tensor? weightsGradient = parameterGradients[0];
            Tensor? biasGradient = parameterGradients[1];
            CheckGradientShape(inputGradient, input.Shape, "the input", nameof(inputGradients));
            CheckGradientShape(weightsGradient, weights.Shape, "the weights", nameof(parameterGradients));
            CheckGradientShape(biasGradient, Bias.Shape, "the biases", nameof(parameterGradients));

            CheckDisjoint(inputGradient, input, "the gradient by the input", "the input", nameof(inputGradients));
            CheckDisjoint(inputGradient, outputGradient, "the gradient by the input", "the gradient by the output", nameof(inputGradients));
            CheckDisjoint(inputGradient, weights.Value, "the gradient by the input", "the weights", nameof(inputGradients));
            CheckDisjoint(weightsGradient, input, "the gradient by the weights", "the input", nameof(parameterGradients));
            CheckDisjoint(weightsGradient, outputGradient, "the gradient by the weights", "the gradient by the output", nameof(parameterGradients));
            CheckDisjoint(weightsGradient, weights.Value, "the gradient by the weights", "the weights", nameof(parameterGradients));
            CheckDisjoint(weightsGradient, inputGradient, "the gradient by the weights", "the gradient by the input", nameof(parameterGradients));
            CheckDisjoint(biasGradient, outputGradient, "the gradient by the biases", "the gradient by the output", nameof(parameterGradients));
            CheckDisjoint(biasGradient, inputGradient, "the gradient by the biases", "the gradient by the input", nameof(parameterGradients));
            CheckDisjoint(biasGradient, weightsGradient, "the gradient by the biases", "the gradient by the weights", nameof(parameterGradients));

            ReadOnlySpan<float> g = outputGradient.Data;
            if (weightsGradient != null)
            {
                MatrixMath.MultiplyTransposedA(g, input.Data, weightsGradient.Data, Units, rows, Inputs, accumulate: true);
            }

            if (biasGradient != null)
            {
                Span<float> biasData = biasGradient.Data;
                for (int unit = 0; unit < Units; unit++)
                {
                    double sum = 0;
                    for (int row = 0; row < rows; row++)
                    {
                        sum += g[row * Units + unit];
                    }

                    biasData[unit] = (float)(biasData[unit] + sum);
                }
            }

            if (inputGradient != null)
            {
                MatrixMath.Multiply(g, weights.Value.Data, inputGradient.Data, rows, Units, Inputs, accumulate: false);
            }
        }

        /// <summary>
        /// "Dense(units)", for example "Dense(128)"
        /// </summary>
        public override string ToString()
        {
            return $"Dense({Units})";
        }

        private static InvalidOperationException NotBuilt()
        {
            return new InvalidOperationException("The layer is not built: call Build with the shapes of the inputs.");
        }

        private T GetSingleInput<T>(IReadOnlyList<T> items, string paramName)
            where T : class
        {
            if (items == null)
            {
                throw new ArgumentNullException(paramName);
            }

            CheckCount(items.Count, 1, "inputs", paramName);
            return items[0] ?? throw new ArgumentNullException(paramName, $"The input of {this} is null.");
        }

        private void CheckCount(int count, int expected, string what, string paramName)
        {
            if (count != expected)
            {
                throw new ArgumentException($"The number of {what} of {this} must be {expected}; it is {count}.", paramName);
            }
        }

        /// <summary>
        /// Checks that a built layer fits the input of one example
        /// </summary>
        private void CheckInputs(Shape inputShape, string paramName)
        {
            if (inputShape[inputShape.Rank - 1] != Inputs)
            {
                throw new ArgumentException(
                    $"{this} was built for {Inputs} inputs, so the last dimension of the input must be {Inputs}; the input is {inputShape}.",
                    paramName);
            }
        }

        private Shape GetOutputShape(Shape inputShape, string paramName)
        {
            try
            {
                return inputShape.WithDimension(inputShape.Rank - 1, Units);
            }
            catch (ArgumentException exception)
            {
                throw new ArgumentException($"{this} cannot take the input {inputShape}: {exception.Message}", paramName, exception);
            }
        }

        private void CheckGradientShape(Tensor? gradient, Shape expected, string what, string paramName)
        {
            if (gradient != null && gradient.Shape != expected)
            {
                throw new ArgumentException($"The gradient of {this} by {what} must have the shape {expected}; it is {gradient.Shape}.", paramName);
            }
        }

        private void CheckDisjoint(Tensor? written, Tensor? read, string writtenName, string readName, string paramName)
        {
            if (written != null && read != null && written.Data.Overlaps(read.Data))
            {
                throw new ArgumentException($"In {this}, {writtenName} overlaps {readName}: a tensor that a layer writes must not overlap the others.", paramName);
            }
        }

        /// <summary>
        /// Checks that the input is [batch, ..., <see cref="Inputs"/>] and that the output is the input with
        /// <see cref="Units"/> as the last dimension; returns the number of rows: the product of the other dimensions
        /// </summary>
        private int CheckShapes(Tensor input, Tensor output, string inputName, string outputName)
        {
            Shape inputShape = input.Shape;
            Shape outputShape = output.Shape;
            int last = inputShape.Rank - 1;
            if (inputShape.Rank < 2 || inputShape[last] != Inputs)
            {
                throw new ArgumentException(
                    $"{this} expects the input [batch, ..., {Inputs}]: the batch first and {Inputs} last; the input is {inputShape}.", inputName);
            }

            bool fits = outputShape.Rank == inputShape.Rank && outputShape[last] == Units;
            for (int axis = 0; fits && axis < last; axis++)
            {
                fits = outputShape[axis] == inputShape[axis];
            }

            if (!fits)
            {
                throw new ArgumentException(
                    $"For the input {inputShape} the output of {this} must be {inputShape.WithDimension(last, Units)}; it is {outputShape}.",
                    outputName);
            }

            return inputShape.ElementCount / Inputs;
        }
    }
}
