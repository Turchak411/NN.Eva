using NN.Eva.Models;
using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;

namespace NN.Eva.Services
{
    /// <summary>
    /// Checks of datasets used by ServiceEvaNN.Train. Will be internal in 2.0
    /// </summary>
    [Obsolete("DatasetChecker will be internal in 2.0: ServiceEvaNN.Train checks the datasets itself, " +
              "the similarity report is made by ServiceEvaNN.CheckDatasetsVectorsSimilarity. See docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
    public class DatasetChecker
    {
        public bool CheckInputDataset(ref string errorMessage, TrainingConfiguration trainConfig, NetworkStructure networkStructure)
        {
            return CheckInputDataset(ref errorMessage, FileManager.LoadTrainingDataset(trainConfig.InputDatasetFilename, trainConfig), networkStructure);
        }

        /// <summary>
        /// Checking the input dataset from a file (in the default format, all rows)
        /// </summary>
        /// <remarks>Restored in 1.1.0: it was removed in 1.0.3.5, and the code compiled against 1.0.3.4 failed with MissingMethodException</remarks>
        [Obsolete("Use CheckInputDataset(ref string, TrainingConfiguration, NetworkStructure) or ServiceEvaNN.Train, which checks the datasets itself. " +
                  "Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public bool CheckInputDataset(ref string errorMessage, string datasetFilepath, NetworkStructure networkStructure)
        {
            return CheckInputDataset(ref errorMessage, FileManager.LoadTrainingDataset(datasetFilepath), networkStructure);
        }

        /// <summary>
        /// Checking already loaded input dataset (all rows)
        /// </summary>
        internal bool CheckInputDataset(ref string errorMessage, List<double[]> dataset, NetworkStructure networkStructure)
        {
            if (dataset.Count == 0)
            {
                errorMessage += "Input dataset is empty!\n";
                return false;
            }

            for(int i = 0; i < dataset.Count; i++)
            {
                if (dataset[i].Length != networkStructure.InputVectorLength)
                {
                    errorMessage += VectorLengthMismatchMessage("Input", i, dataset[i].Length,
                                                                "the network's input vector length", networkStructure.InputVectorLength);
                    return false;
                }
            }

            errorMessage += "";
            return true;
        }

        public bool CheckOutputDataset(ref string errorMessage, TrainingConfiguration trainConfig, NetworkStructure networkStructure)
        {
            return CheckOutputDataset(ref errorMessage, FileManager.LoadTrainingDataset(trainConfig.OutputDatasetFilename, trainConfig), networkStructure);
        }

        /// <summary>
        /// Checking the output dataset from a file (in the default format, all rows)
        /// </summary>
        /// <remarks>Restored in 1.1.0: it was removed in 1.0.3.5, and the code compiled against 1.0.3.4 failed with MissingMethodException</remarks>
        [Obsolete("Use CheckOutputDataset(ref string, TrainingConfiguration, NetworkStructure) or ServiceEvaNN.Train, which checks the datasets itself. " +
                  "Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public bool CheckOutputDataset(ref string errorMessage, string datasetFilepath, NetworkStructure networkStructure)
        {
            return CheckOutputDataset(ref errorMessage, FileManager.LoadTrainingDataset(datasetFilepath), networkStructure);
        }

        /// <summary>
        /// Checking already loaded output dataset (all rows)
        /// </summary>
        internal bool CheckOutputDataset(ref string errorMessage, List<double[]> dataset, NetworkStructure networkStructure)
        {
            if (dataset.Count == 0)
            {
                errorMessage += "Output dataset is empty!\n";
                return false;
            }

            int outputVectorLength = networkStructure.NeuronsByLayers[networkStructure.NeuronsByLayers.Length - 1];

            for (int i = 0; i < dataset.Count; i++)
            {
                if (dataset[i].Length != outputVectorLength)
                {
                    errorMessage += VectorLengthMismatchMessage("Output", i, dataset[i].Length,
                                                                "the number of neurons in the network's output layer", outputVectorLength);
                    return false;
                }
            }

            errorMessage += "no_errors";
            return true;
        }

        /// <summary>
        /// Message about a data row whose number of values (columns) differs from the network's structure.
        /// Before, the number of values was called "rows"
        /// </summary>
        private static string VectorLengthMismatchMessage(string datasetName, int rowIndex, int valuesCount, string requirement, int requiredCount)
        {
            return "-----------------------------------------\n" +
                   $"{datasetName} dataset does not match existent network's structure!\n" +
                   $"Data row {rowIndex + 1} (the header, empty lines and comments are not counted) has {valuesCount} values (columns), " +
                   $"but {requirement} is {requiredCount}.\n" +
                   "-----------------------------------------\n";
        }

        public bool CheckTrainingSetsCounts(ref string errorMessage, TrainingConfiguration trainConfig)
        {
            return CheckTrainingSetsCounts(ref errorMessage,
                                           FileManager.LoadTrainingDataset(trainConfig.InputDatasetFilename, trainConfig),
                                           FileManager.LoadTrainingDataset(trainConfig.OutputDatasetFilename, trainConfig));
        }

        /// <summary>
        /// Checking the rows counts of the datasets from files (in the default format)
        /// </summary>
        /// <remarks>Restored in 1.1.0: it was removed in 1.0.3.5, and the code compiled against 1.0.3.4 failed with MissingMethodException</remarks>
        [Obsolete("Use CheckTrainingSetsCounts(ref string, TrainingConfiguration) or ServiceEvaNN.Train, which checks the datasets itself. " +
                  "Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public bool CheckTrainingSetsCounts(ref string errorMessage, string inputSetFilepath, string outputSetFilepath)
        {
            return CheckTrainingSetsCounts(ref errorMessage,
                                           FileManager.LoadTrainingDataset(inputSetFilepath),
                                           FileManager.LoadTrainingDataset(outputSetFilepath));
        }

        /// <summary>
        /// Checking rows counts of already loaded datasets
        /// </summary>
        internal bool CheckTrainingSetsCounts(ref string errorMessage, List<double[]> inputSets, List<double[]> outputSets)
        {
            if (inputSets.Count != outputSets.Count)
            {
                errorMessage += $"-----------------------------------------\n" +
                                $"Input and output datasets have different numbers of data rows!\n" +
                                $"Input dataset has: { inputSets.Count } rows.\n" +
                                $"Output dataset has: { outputSets.Count } rows.\n" +
                                $"-----------------------------------------\n";
                return false;
            }

            errorMessage += "no_errors";
            return true;
        }

        public void DoSimilarityGraphicReport(TrainingConfiguration trainConfig, string reportFilename)
        {
            // Only input vectors are compared, so the whole input file is loaded in its own order:
            DoSimilarityGraphicReport(FileManager.LoadTrainingDataset(trainConfig.InputDatasetFilename, trainConfig), reportFilename);
        }

        public void DoSimilarityGraphicReport(string inputSetFilepath, string reportFilename)
        {
            DoSimilarityGraphicReport(FileManager.LoadTrainingDataset(inputSetFilepath), reportFilename);
        }

        /// <summary>
        /// Similarity report: for every data row - the average cosine similarity of its vector to the vectors of all other rows.
        /// The rows with the lowest average similarity are listed as possible outliers
        /// </summary>
        /// <exception cref="InvalidDataException">Fewer than 2 data rows or rows of different lengths</exception>
        private void DoSimilarityGraphicReport(List<double[]> inputSets, string reportFilename)
        {
            if (inputSets.Count < 2)
            {
                // Before, one row gave a division by zero:
                throw new InvalidDataException($"The similarity report needs at least 2 data rows, the dataset has {inputSets.Count}.");
            }

            for (int i = 1; i < inputSets.Count; i++)
            {
                if (inputSets[i].Length != inputSets[0].Length)
                {
                    throw new InvalidDataException($"Data row {i + 1} has {inputSets[i].Length} values, " +
                                                   $"but data row 1 has {inputSets[0].Length}: the rows can not be compared.");
                }
            }

            // Sum of similarities of every row to the other rows (the similarity is symmetric, so every pair is calculated once).
            // Before, the sum started from 5.0 instead of 0:
            double[] similaritySums = new double[inputSets.Count];

            // The norm of every vector is calculated once (before, for every pair):
            double[] norms = inputSets.Select(GetNorm).ToArray();

            for (int i = 0; i < inputSets.Count; i++)
            {
                for (int k = i + 1; k < inputSets.Count; k++)
                {
                    double similarity = GetSimilarity(inputSets[i], inputSets[k], norms[i], norms[k]);

                    similaritySums[i] += similarity;
                    similaritySums[k] += similarity;
                }
            }

            List<double> avgSimilarities = similaritySums.Select(sum => sum / (inputSets.Count - 1)).ToList();

            // Creating the report file:
            CreateReportFile(reportFilename, inputSets, avgSimilarities, 75);
        }

        /// <summary>
        /// Cosine similarity of two vectors: 1 - the same direction, 0 - orthogonal (or a zero vector), -1 - opposite
        /// </summary>
        /// <param name="set0"></param>
        /// <param name="set1"></param>
        /// <param name="norm0">GetNorm(set0)</param>
        /// <param name="norm1">GetNorm(set1)</param>
        private static double GetSimilarity(double[] set0, double[] set1, double norm0, double norm1)
        {
            double upValue = 0;

            for (int i = 0; i < set0.Length; i++)
            {
                upValue += set0[i] * set1[i];
            }

            return upValue / (norm0 * norm1);
        }

        /// <summary>
        /// Norm of a vector; 1e-16 is added to every square, so a zero vector has a non-zero norm (the similarity is 0, not NaN)
        /// </summary>
        private static double GetNorm(double[] set)
        {
            double sum = 0;

            for (int i = 0; i < set.Length; i++)
            {
                sum += set[i] * set[i] + 1e-16;
            }

            return Math.Sqrt(sum);
        }

        /// <summary>
        /// Position of the average similarity between the lowest (0) and the highest (1) one of the dataset.
        /// Before, the similarity was divided by the highest one: a negative or zero highest similarity
        /// gave a value out of [0, 1], and the color of the image could not be created
        /// </summary>
        internal static List<double> NormalizeSimilarities(List<double> avgSimilarities)
        {
            double min = avgSimilarities.Min();
            double max = avgSimilarities.Max();

            // All rows are equally similar to the others: none of them is an outlier
            if (!(max > min))
            {
                return avgSimilarities.Select(x => 1.0).ToList();
            }

            return avgSimilarities.Select(x => Math.Min(1.0, Math.Max(0.0, (x - min) / (max - min)))).ToList();
        }

        /// <summary>
        /// Rows whose average similarity is in the lower half of the range [lowest, highest] are listed as possible outliers
        /// </summary>
        private const double LeastSimilarRowsThreshold = 0.5;

        private void CreateReportFile(string reportFilename, List<double[]> inputSets, List<double> avgSimilarities, int imgHeight)
        {
            if(Directory.Exists(reportFilename))
            {
                Directory.Delete(reportFilename, true);
            }

            Directory.CreateDirectory(reportFilename);

            // Drawing result image:
            // The files are named after the report, not after its path (before, a path put them next to the folder):
            CreateVisualisationFiles(Path.Combine(reportFilename, Path.GetFileName(reportFilename)), inputSets, avgSimilarities, imgHeight);

            // Zipping all files:
            ZipFile.CreateFromDirectory(reportFilename, reportFilename + ".zip");
            Directory.Delete(reportFilename, true);
        }

        private void CreateVisualisationFiles(string generalFilePath, List<double[]> inputSets, List<double> avgSimilarities, int imgHeight = 75)
        {
            List<double> normalizedSimilarities = NormalizeSimilarities(avgSimilarities);

            // Data row indexes for the metafile:
            List<int> leastSimilarRows = new List<int>();

            // One column of the image per data row: green - the most similar to the other rows, red - the least similar.
            // Colors as 0xRRGGBB:
            int[] columnColors = new int[avgSimilarities.Count];

            for (int x = 0; x < columnColors.Length; x++)
            {
                double percent = normalizedSimilarities[x];

                if (percent < LeastSimilarRowsThreshold)
                {
                    leastSimilarRows.Add(x);
                }

                columnColors[x] = ((int)(255 * (1 - percent)) << 16) | ((int)(255 * percent) << 8);
            }

            // PNG is written by the library itself: before, System.Drawing made the report fail outside Windows
            // (PlatformNotSupportedException on .NET 6+):
            PngWriter.Write(generalFilePath + ".png", columnColors.Length, imgHeight, (x, y) => columnColors[x]);

            CreateMetafile(generalFilePath + ".txt", inputSets, avgSimilarities, leastSimilarRows);
        }

        /// <summary>
        /// Text part of the report: what is measured, the range of similarities and the least similar rows.
        /// Numbers are written culture-invariant
        /// </summary>
        private void CreateMetafile(string filePath, List<double[]> inputSets, List<double> avgSimilarities, List<int> leastSimilarRows)
        {
            using (StreamWriter fileWriter = new StreamWriter(filePath, false))
            {
                fileWriter.WriteLine("Vectors similarity report");
                fileWriter.WriteLine("=============");
                fileWriter.WriteLine("Data rows: " + inputSets.Count + " (the header, empty lines and comments are not counted).");
                fileWriter.WriteLine("Similarity of two rows: cosine similarity of their vectors " +
                                     "(1 - the same direction, 0 - orthogonal, -1 - opposite).");
                fileWriter.WriteLine("Average similarity of a row: mean of its similarities to all other rows.");
                fileWriter.WriteLine("Average similarity: lowest " + FileNumberFormat.Format(avgSimilarities.Min()) +
                                     ", highest " + FileNumberFormat.Format(avgSimilarities.Max()) +
                                     ", mean " + FileNumberFormat.Format(avgSimilarities.Average()) + ".");
                fileWriter.WriteLine("Image (.png): one column per data row in the order of the dataset; " +
                                     "green - the most similar to the other rows, red - the least similar.");
                fileWriter.WriteLine();
                fileWriter.WriteLine("=============");
                fileWriter.WriteLine("Least similar rows (possible outliers or mistakes in the data): " + leastSimilarRows.Count);
                fileWriter.WriteLine("Their average similarity is in the lower half of the range [lowest, highest].");
                fileWriter.WriteLine("=============");

                foreach (int rowIndex in leastSimilarRows)
                {
                    fileWriter.Write($"[Data row {rowIndex + 1}]\tAverage similarity: {FileNumberFormat.Format(avgSimilarities[rowIndex])}\tValues:");

                    foreach (double rowValue in inputSets[rowIndex])
                    {
                        fileWriter.Write(" " + FileNumberFormat.Format(rowValue));
                    }

                    fileWriter.WriteLine();
                }
            }
        }
    }
}
