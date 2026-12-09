using System;
using System.Collections.Generic;
using System.Globalization;

namespace NN.Eva.Optimizers
{
    /// <summary>
    /// Stochastic gradient descent: θ ← θ − η·g for each element of a parameter, as torch.optim.SGD without momentum
    /// </summary>
    /// <remarks>
    /// The difference is computed in double and rounded to float once. The optimizer keeps no state of the parameters.
    /// A step allocates nothing
    /// </remarks>
    public sealed class Sgd : IOptimizer
    {
        private readonly HashSet<Parameter> _seen = new HashSet<Parameter>();
        private double _learningRate;

        /// <summary>
        /// Gradient descent with the learning rate η
        /// </summary>
        /// <param name="learningRate">The learning rate η: finite and not negative</param>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="learningRate"/> is negative, infinite or NaN</exception>
        public Sgd(double learningRate)
        {
            _learningRate = OptimizerChecks.CheckLearningRate(learningRate, nameof(learningRate));
        }

        /// <inheritdoc/>
        public double LearningRate
        {
            get => _learningRate;
            set => _learningRate = OptimizerChecks.CheckLearningRate(value, nameof(value));
        }

        /// <inheritdoc/>
        public void Step(IReadOnlyList<Parameter> parameters)
        {
            OptimizerChecks.CheckParameters(this, parameters, _seen, nameof(parameters));

            double rate = _learningRate;
            for (int index = 0; index < parameters.Count; index++)
            {
                Parameter parameter = parameters[index];
                if (!OptimizerChecks.IsTrained(parameter))
                {
                    continue;
                }

                Span<float> value = parameter.Value.Data;
                ReadOnlySpan<float> gradient = parameter.Gradient.Data;
                for (int i = 0; i < value.Length; i++)
                {
                    value[i] = (float)(value[i] - rate * gradient[i]);
                }
            }
        }

        /// <summary>
        /// The name with the settings, for example "Sgd(learningRate: 0.01)"
        /// </summary>
        public override string ToString()
        {
            return string.Format(CultureInfo.InvariantCulture, "Sgd(learningRate: {0:R})", _learningRate);
        }
    }
}
