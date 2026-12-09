using System;

namespace NN.Eva.Models
{
    /// <summary>
    /// Format of dataset files: the column separator and whether there is a header line
    /// </summary>
    internal sealed class DatasetFormat
    {
        /// <summary>
        /// Columns separated by one or more spaces or tabs, no header (the format of previous versions)
        /// </summary>
        public static readonly DatasetFormat Default = new DatasetFormat(null, false);

        public DatasetFormat(char? columnSeparator, bool hasHeader)
        {
            CheckColumnSeparator(columnSeparator);

            ColumnSeparator = columnSeparator;
            HasHeader = hasHeader;
        }

        /// <summary>
        /// Separator of columns; null - one or more spaces or tabs
        /// </summary>
        public char? ColumnSeparator { get; }

        public bool HasHeader { get; }

        /// <summary>
        /// Columns are separated by runs of whitespace (a space or tab given as the separator is treated the same way)
        /// </summary>
        public bool IsWhitespaceSeparated => ColumnSeparator == null || char.IsWhiteSpace(ColumnSeparator.Value);

        public static DatasetFormat From(TrainingConfiguration trainingConfig)
        {
            return trainingConfig.DatasetColumnSeparator == null && !trainingConfig.DatasetHasHeader
                ? Default
                : new DatasetFormat(trainingConfig.DatasetColumnSeparator, trainingConfig.DatasetHasHeader);
        }

        /// <exception cref="ArgumentException">The character can be a part of a number or starts a comment</exception>
        public static void CheckColumnSeparator(char? columnSeparator)
        {
            if (columnSeparator == null)
            {
                return;
            }

            char separator = columnSeparator.Value;

            if (char.IsLetterOrDigit(separator) || separator == '.' || separator == '-' || separator == '+' || separator == '#')
            {
                throw new ArgumentException($"'{separator}' can't be a column separator: it can be a part of a number or starts a comment.", nameof(columnSeparator));
            }
        }
    }
}
