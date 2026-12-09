using System;

namespace NN.Eva.Models
{
    /// <summary>
    /// Row of a test dataset (see FileManager.LoadTestDataset): its name and the input vector
    /// </summary>
    public struct TrainObject
    {
        /// <summary>
        /// Name of the row (the first column of the test dataset)
        /// </summary>
        [Obsolete("A public field of a mutable structure. Use the property Content. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public string _content;

        /// <summary>
        /// Input vector of the row
        /// </summary>
        [Obsolete("A public field of a mutable structure. Use the property VectorValues. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public double[] _vectorValues;

        public TrainObject(string content, double[] vectorValues)
        {
#pragma warning disable CS0618 // The fields are kept for the code of previous versions
            _content = content;
            _vectorValues = vectorValues;
#pragma warning restore CS0618
        }

        /// <summary>
        /// Name of the row (the first column of the test dataset). Before, there was only the public field _content
        /// </summary>
#pragma warning disable CS0618 // The fields are kept for the code of previous versions
        public string Content => _content;

        /// <summary>
        /// Input vector of the row. Before, there was only the public field _vectorValues
        /// </summary>
        public double[] VectorValues => _vectorValues;
#pragma warning restore CS0618
    }
}
