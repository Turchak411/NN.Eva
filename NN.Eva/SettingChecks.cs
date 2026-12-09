using System;
using System.Globalization;

namespace NN.Eva
{
    /// <summary>
    /// The checks and the text of the float settings of the factories, as <see cref="Initializer.Constant"/> and
    /// <see cref="Layers.Activation.LeakyRelu"/>: the same checks give the same messages and names
    /// </summary>
    internal static class SettingChecks
    {
        /// <summary>
        /// Returns the finite setting, −0 as +0, so the values and the text do not depend on the sign of zero
        /// </summary>
        /// <param name="value">The setting</param>
        /// <param name="paramName">The name of the parameter for the exception</param>
        /// <param name="what">The setting in the message, for example "The negative slope"</param>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="value"/> is not finite</exception>
        public static float CheckFinite(float value, string paramName, string what)
        {
            if (float.IsNaN(value) || float.IsInfinity(value))
            {
                throw new ArgumentOutOfRangeException(paramName, value, what + " must be finite.");
            }

            // -0 == 0: the assignment makes it +0
            return value == 0 ? 0 : value;
        }

        /// <summary>
        /// The name with the setting, for example "LeakyRelu(0.2)": the shortest text that gives the same float
        /// </summary>
        public static string Format(string name, float value)
        {
            return string.Format(CultureInfo.InvariantCulture, "{0}({1:R})", name, value);
        }
    }
}
