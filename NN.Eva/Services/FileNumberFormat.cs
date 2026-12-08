using System;
using System.Globalization;

namespace NN.Eva.Services
{
    /// <summary>
    /// Format of numbers in memory and dataset files. It does not depend on the current culture of the process:
    /// numbers are written with the invariant culture (decimal point) and exact round-trip precision.
    /// Reading accepts both a decimal point and a decimal comma, so memory and datasets written
    /// by previous versions (ru-RU format, decimal comma) are still loaded
    /// </summary>
    internal static class FileNumberFormat
    {
        private static readonly CultureInfo Culture = CultureInfo.InvariantCulture;

#if NETSTANDARD2_0
        // "R" does not always round-trip on .NET Framework (it may run the netstandard2.0 build), "G17" always does:
        private const string RoundTripFormat = "G17";
#else
        // Since .NET Core 3.0 "R" is the shortest string that round-trips:
        private const string RoundTripFormat = "R";
#endif

        public static string Format(double value)
        {
            return value.ToString(RoundTripFormat, Culture);
        }

        public static bool TryParse(string token, out double value)
        {
            // There are no thousands separators in the files, so a comma can only be the decimal separator of an old file:
            if (token.IndexOf(',') >= 0)
            {
                token = token.Replace(',', '.');
            }

            return double.TryParse(token, NumberStyles.Float, Culture, out value);
        }

        /// <exception cref="FormatException">The token is not a number</exception>
        public static double Parse(string token)
        {
            if (!TryParse(token, out double value))
            {
                throw new FormatException($"\"{token}\" is not a number.");
            }

            return value;
        }

        public static int ParseInt(string token)
        {
            return int.Parse(token, NumberStyles.Integer, Culture);
        }
    }
}
