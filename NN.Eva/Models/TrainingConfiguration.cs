using System;

namespace NN.Eva.Models
{
    public class TrainingConfiguration : TrainingConfigurationLite
    {
        /// <summary>
        /// Training algorithm type
        /// </summary>
        public TrainingAlgorithmType TrainingAlgorithmType { get; set; }

        /// <summary>
        /// Filepath to input dataset
        /// </summary>
        public string InputDatasetFilename { get; set; }

        /// <summary>
        /// Filepath to output dataset
        /// </summary>
        public string OutputDatasetFilename { get; set; }

        /// <summary>
        /// Separator of columns in the dataset files.
        /// Default - null: one or more spaces or tabs.
        /// For CSV files set ',' (numbers must use a decimal point) or ';' (a decimal point or comma).
        /// In every format empty lines and lines starting with '#' are skipped
        /// </summary>
        /// <exception cref="ArgumentException">The character can be a part of a number</exception>
        public char? DatasetColumnSeparator
        {
            get
            {
                return datasetColumnSeparator;
            }
            set
            {
                DatasetFormat.CheckColumnSeparator(value);
                datasetColumnSeparator = value;
            }
        }

        private char? datasetColumnSeparator;

        /// <summary>
        /// Whether the first line of the dataset files (after empty lines and comments) is a header with column names.
        /// Default - false
        /// </summary>
        public bool DatasetHasHeader { get; set; }

        /// <summary>
        /// Training set size percent
        /// Default - 0%
        /// </summary>
        public int ValidationSetSize
        {
            get
            {
                return validationSetSize;
            }
            set
            {
                if (value < 0 || value > 100)
                {
                    throw new ArgumentOutOfRangeException(nameof(value), "Value can't be below 0 or above 100!");
                }

                validationSetSize = value;
            }
        }

        private int validationSetSize = 0;

        /// <summary>
        /// Seed of the random split into training and validation sets.
        /// Default - null: a new random split on every training;
        /// set a value to get the same split on every run (reproducible results)
        /// </summary>
        public int? ValidationSplitSeed { get; set; }
    }
}
