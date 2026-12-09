using System;
using System.Collections.Generic;
using System.Globalization;

namespace NN.Eva.Optimizers
{
    /// <summary>
    /// The checks of the optimizers of the library: the same checks give the same messages
    /// </summary>
    internal static class OptimizerChecks
    {
        /// <summary>
        /// Returns the learning rate if it is finite and not negative
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The learning rate is negative, infinite or NaN</exception>
        public static double CheckLearningRate(double value, string paramName)
        {
            if (!(value >= 0) || double.IsInfinity(value))
            {
                throw new ArgumentOutOfRangeException(paramName, value, "The learning rate must be finite and not negative.");
            }

            // -0 == 0: the assignment makes it +0
            return value == 0 ? 0 : value;
        }

        /// <summary>
        /// Checks the list of a step before the step changes anything: no null and no parameter twice. A parameter twice
        /// would be changed twice; a shared parameter is listed once (docs/GENERATIVE_PLAN.md, 2.4)
        /// </summary>
        /// <param name="optimizer">The optimizer, for the message</param>
        /// <param name="parameters">The list</param>
        /// <param name="seen">The set of the optimizer, empty: reused, so a step allocates nothing; empty on return</param>
        /// <param name="paramName">The name of the parameter for the exception</param>
        public static void CheckParameters(IOptimizer optimizer, IReadOnlyList<Parameter> parameters, HashSet<Parameter> seen, string paramName)
        {
            if (parameters == null)
            {
                throw new ArgumentNullException(paramName);
            }

            try
            {
                for (int index = 0; index < parameters.Count; index++)
                {
                    Parameter parameter = parameters[index];
                    if (parameter == null)
                    {
                        throw new ArgumentException(
                            string.Format(CultureInfo.InvariantCulture, "The parameter {0} of the step of {1} is null.", index, optimizer),
                            paramName);
                    }

                    if (!seen.Add(parameter))
                    {
                        throw new ArgumentException(
                            string.Format(
                                CultureInfo.InvariantCulture,
                                "The parameter {0} \"{1}\" of the step of {2} is in the list twice: list a shared parameter once.",
                                index,
                                parameter,
                                optimizer),
                            paramName);
                    }
                }
            }
            finally
            {
                seen.Clear();
            }
        }

        /// <summary>
        /// True for a parameter that a step changes: trainable and not frozen
        /// </summary>
        public static bool IsTrained(Parameter parameter)
        {
            return parameter.Trainable && !parameter.Frozen;
        }
    }
}
